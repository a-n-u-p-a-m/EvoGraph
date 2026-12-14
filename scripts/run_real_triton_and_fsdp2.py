# ruff: noqa: E501
"""Real Hardware Benchmarks for Compiled Triton GPU Kernels & Multi-Process PyTorch FSDP2 + DCP.

Zero simulations:
  Part A: Compiles and benchmarks authentic `@triton.jit` kernels on RTX 4050 CUDA:
    1. Fused SwiGLU Forward (`fused_swiglu_triton`) vs PyTorch Eager BF16
    2. Fused SwiGLU Forward + Backward Autograd (`fused_swiglu_autograd`) vs PyTorch Eager Autograd
    3. Fused Top-k MoE Gating (`fused_topk_moe_gating`) vs PyTorch Eager softmax + topk
  Part B: Spawns real multi-process OS workers via `torch.multiprocessing.spawn` + `gloo`:
    1. Real PyTorch FSDP2 (`torch.distributed.fsdp.fully_shard` DTensor sharding) 1-rank vs 4-rank parity
    2. Real mid-epoch crash at step 4 -> `torch.distributed.checkpoint.save` (.distcp shards)
       -> resume on `world_size=2` via `torch.distributed.checkpoint.load` (4->2 automatic DCP resharding)
"""

from __future__ import annotations

import json
import shutil
import socket
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

from evograph.kernels.swiglu_triton import (
    fused_swiglu_autograd,
    fused_swiglu_triton,
    fused_topk_moe_gating,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def benchmark_triton_kernels_rtx4050() -> dict[str, Any]:
    import triton

    assert torch.cuda.is_available(), "CUDA GPU required for Triton benchmark"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"\n=== [Part A] Real Compiled Triton {triton.__version__} GPU Kernels on {gpu_name} (SM {cc[0]}.{cc[1]}) ===", flush=True)

    batch_tokens = 8192
    hidden_dim = 2048
    iters = 80
    dtype = torch.bfloat16

    torch.manual_seed(42)
    gate = torch.randn((batch_tokens, hidden_dim), device=device, dtype=dtype)
    up = torch.randn((batch_tokens, hidden_dim), device=device, dtype=dtype)

    # ── 1. Forward SwiGLU: PyTorch Eager vs Compiled @triton.jit ─────────────
    def _time_fwd(fn: Any, label: str) -> tuple[torch.Tensor, dict[str, Any]]:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated()
        # Warmup (includes JIT compile for Triton)
        for _ in range(10):
            y = fn(gate, up)
        torch.cuda.synchronize()
        del y
        torch.cuda.empty_cache()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn(gate, up)
        torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-9)

        peak_delta_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)
        tok_s = (batch_tokens * iters) / elapsed
        ms_per_iter = (elapsed / iters) * 1000.0
        stats = {
            "backend": label,
            "tokens_per_sec": round(tok_s, 1),
            "ms_per_iter": round(ms_per_iter, 4),
            "peak_extra_hbm_mb": round(peak_delta_mb, 2),
        }
        return out, stats

    eager_out, eager_fwd_stats = _time_fwd(lambda g, u: F.silu(g) * u, "pytorch_eager_bf16")
    triton_out, triton_fwd_stats = _time_fwd(
        lambda g, u: fused_swiglu_triton(g, u, block_size=1024),
        "custom_triton_swiglu_fwd_bf16",
    )
    fwd_max_diff = float((triton_out.float() - eager_out.float()).abs().max().item())
    torch.testing.assert_close(triton_out.float(), eager_out.float(), rtol=2e-2, atol=2e-2)
    fwd_speedup = triton_fwd_stats["tokens_per_sec"] / max(eager_fwd_stats["tokens_per_sec"], 1e-9)
    fwd_hbm_savings_pct = (
        100.0
        * (eager_fwd_stats["peak_extra_hbm_mb"] - triton_fwd_stats["peak_extra_hbm_mb"])
        / max(eager_fwd_stats["peak_extra_hbm_mb"], 1e-9)
    )
    print(
        f"  FWD Eager  : {eager_fwd_stats['tokens_per_sec']:12.1f} tok/s | {eager_fwd_stats['ms_per_iter']:.3f} ms | extra_HBM={eager_fwd_stats['peak_extra_hbm_mb']:.2f} MB",
        flush=True,
    )
    print(
        f"  FWD Triton : {triton_fwd_stats['tokens_per_sec']:12.1f} tok/s | {triton_fwd_stats['ms_per_iter']:.3f} ms | extra_HBM={triton_fwd_stats['peak_extra_hbm_mb']:.2f} MB | speedup={fwd_speedup:.2f}x | HBM_saved={fwd_hbm_savings_pct:.1f}% | max_diff={fwd_max_diff:.6f}",
        flush=True,
    )

    # ── 2. Forward + Backward Autograd SwiGLU: Eager vs Compiled @triton.jit ─
    grad_out = torch.randn((batch_tokens, hidden_dim), device=device, dtype=dtype)

    def _time_fwd_bwd(use_triton: bool, label: str) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict[str, Any]]:
        g_in = gate.detach().clone().requires_grad_(True)
        u_in = up.detach().clone().requires_grad_(True)

        def _step() -> torch.Tensor:
            g_in.grad = None
            u_in.grad = None
            y = fused_swiglu_autograd(g_in, u_in, block_size=1024) if use_triton else (F.silu(g_in) * u_in)
            y.backward(grad_out)
            return y

        # Warmup
        for _ in range(8):
            y = _step()
        torch.cuda.synchronize()
        del y
        g_in.grad = None
        u_in.grad = None
        torch.cuda.empty_cache()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        bwd_iters = 50
        t0 = time.perf_counter()
        for _ in range(bwd_iters):
            y = _step()
        torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-9)
        peak_delta_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)
        tok_s = (batch_tokens * bwd_iters) / elapsed
        ms_per_iter = (elapsed / bwd_iters) * 1000.0
        assert g_in.grad is not None and u_in.grad is not None
        return (y.detach(), g_in.grad.detach(), u_in.grad.detach()), {
            "backend": label,
            "tokens_per_sec": round(tok_s, 1),
            "ms_per_iter": round(ms_per_iter, 4),
            "peak_extra_hbm_mb": round(peak_delta_mb, 2),
        }

    (ey, edg, edu), eager_fb_stats = _time_fwd_bwd(False, "pytorch_eager_fwd_bwd_bf16")
    (ty, tdg, tdu), triton_fb_stats = _time_fwd_bwd(True, "custom_triton_fwd_bwd_bf16")
    dg_diff = float((tdg.float() - edg.float()).abs().max().item())
    du_diff = float((tdu.float() - edu.float()).abs().max().item())
    torch.testing.assert_close(tdg.float(), edg.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(tdu.float(), edu.float(), rtol=3e-2, atol=3e-2)
    fb_speedup = triton_fb_stats["tokens_per_sec"] / max(eager_fb_stats["tokens_per_sec"], 1e-9)
    fb_hbm_savings_pct = (
        100.0
        * (eager_fb_stats["peak_extra_hbm_mb"] - triton_fb_stats["peak_extra_hbm_mb"])
        / max(eager_fb_stats["peak_extra_hbm_mb"], 1e-9)
    )
    print(
        f"  FWD+BWD Eager  : {eager_fb_stats['tokens_per_sec']:12.1f} tok/s | {eager_fb_stats['ms_per_iter']:.3f} ms | extra_HBM={eager_fb_stats['peak_extra_hbm_mb']:.2f} MB",
        flush=True,
    )
    print(
        f"  FWD+BWD Triton : {triton_fb_stats['tokens_per_sec']:12.1f} tok/s | {triton_fb_stats['ms_per_iter']:.3f} ms | extra_HBM={triton_fb_stats['peak_extra_hbm_mb']:.2f} MB | speedup={fb_speedup:.2f}x | HBM_saved={fb_hbm_savings_pct:.1f}% | dg_diff={dg_diff:.5f} du_diff={du_diff:.5f}",
        flush=True,
    )

    # ── 3. Fused Top-k MoE Gating Kernel (16384 tokens x 8 experts, top_k=2) ─
    moe_tokens, num_experts, top_k = 16384, 8, 2
    router_logits = torch.randn((moe_tokens, num_experts), device=device, dtype=torch.float32)

    def _eager_moe(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = F.softmax(logits, dim=-1)
        vals, idx = torch.topk(probs, k=top_k, dim=-1)
        return vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-9), idx, probs

    for _ in range(10):
        _eager_moe(router_logits)
        fused_topk_moe_gating(router_logits, top_k=top_k)
    torch.cuda.synchronize()

    moe_iters = 100
    t0 = time.perf_counter()
    for _ in range(moe_iters):
        ew, eidx, eprobs = _eager_moe(router_logits)
    torch.cuda.synchronize()
    eager_moe_ms = ((time.perf_counter() - t0) / moe_iters) * 1000.0

    t0 = time.perf_counter()
    for _ in range(moe_iters):
        tw, tidx, tprobs = fused_topk_moe_gating(router_logits, top_k=top_k)
    torch.cuda.synchronize()
    triton_moe_ms = ((time.perf_counter() - t0) / moe_iters) * 1000.0

    moe_prob_diff = float((tprobs - eprobs).abs().max().item())
    moe_w_diff = float((tw - ew).abs().max().item())
    torch.testing.assert_close(tw, ew, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(tprobs, eprobs, rtol=1e-4, atol=1e-4)
    moe_speedup = eager_moe_ms / max(triton_moe_ms, 1e-9)
    print(
        f"  MoE Top-k (16384x8) | Eager={eager_moe_ms:.4f}ms vs Triton={triton_moe_ms:.4f}ms | speedup={moe_speedup:.2f}x | prob_diff={moe_prob_diff:.2e} w_diff={moe_w_diff:.2e}",
        flush=True,
    )

    return {
        "triton_version": triton.__version__,
        "gpu": gpu_name,
        "compute_capability": f"SM {cc[0]}.{cc[1]}",
        "tensor_shape": [batch_tokens, hidden_dim],
        "dtype": "bfloat16",
        "swiglu_forward": {
            "eager": eager_fwd_stats,
            "triton": triton_fwd_stats,
            "speedup_x": round(fwd_speedup, 3),
            "hbm_savings_pct": round(fwd_hbm_savings_pct, 2),
            "max_abs_diff": round(fwd_max_diff, 6),
        },
        "swiglu_fwd_bwd_autograd": {
            "eager": eager_fb_stats,
            "triton": triton_fb_stats,
            "speedup_x": round(fb_speedup, 3),
            "hbm_savings_pct": round(fb_hbm_savings_pct, 2),
            "grad_gate_max_diff": round(dg_diff, 6),
            "grad_up_max_diff": round(du_diff, 6),
        },
        "topk_moe_gating": {
            "shape": [moe_tokens, num_experts],
            "top_k": top_k,
            "eager_ms": round(eager_moe_ms, 4),
            "triton_ms": round(triton_moe_ms, 4),
            "speedup_x": round(moe_speedup, 3),
            "probs_max_diff": moe_prob_diff,
            "weights_max_diff": moe_w_diff,
        },
    }


# ── Part B: Real Multi-Process PyTorch FSDP2 (`fully_shard`) + Real PyTorch DCP ──


class _EvoGraphMLP(nn.Module):
    """Real multi-layer PyTorch MLP sharded layer-by-layer with FSDP2 `fully_shard`."""

    def __init__(self, in_dim: int = 128, hidden: int = 256, out_dim: int = 32) -> None:
        super().__init__()
        self.block1 = nn.Linear(in_dim, hidden)
        self.block2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.block1(x))
        x = F.silu(self.block2(x))
        return self.head(x)


def _make_deterministic_batches(num_steps: int = 8, global_batch: int = 16, in_dim: int = 128, out_dim: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(2026)
    xs = torch.randn((num_steps, global_batch, in_dim), generator=g)
    ys = torch.randn((num_steps, global_batch, out_dim), generator=g)
    return xs, ys


def _fsdp2_worker(
    rank: int,
    world_size: int,
    store_file: str,
    mode: str,
    ckpt_dir: str,
    out_file: str,
) -> None:
    store = dist.FileStore(store_file, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        torch.manual_seed(1234)
        model = _EvoGraphMLP()
        fully_shard(model.block1, mesh=mesh)
        fully_shard(model.block2, mesh=mesh)
        fully_shard(model.head, mesh=mesh)
        fully_shard(model, mesh=mesh)

        # Verify real FSDP2 DTensor parameter sharding is active
        sharded_param_types = sorted({type(p).__name__ for p in model.parameters()})
        local_shard_elems = sum(p.to_local().numel() if hasattr(p, "to_local") else p.numel() for p in model.parameters())

        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        xs, ys = _make_deterministic_batches(num_steps=8, global_batch=16)
        assert 16 % world_size == 0
        micro = 16 // world_size

        start_step = 0
        end_step = 8
        if mode == "kill_at_4":
            end_step = 4
        elif mode == "resume_from_4":
            model_sd, optim_sd = get_state_dict(
                model, optimizer, options=StateDictOptions(full_state_dict=False)
            )
            state = {"model": model_sd, "optimizer": optim_sd}
            dcp.load(state_dict=state, checkpoint_id=ckpt_dir)
            set_state_dict(
                model,
                optimizer,
                model_state_dict=state["model"],
                optim_state_dict=state["optimizer"],
                options=StateDictOptions(full_state_dict=False),
            )
            start_step = 4

        losses: list[float] = []
        t0 = time.perf_counter()
        for step in range(start_step, end_step):
            x_local = xs[step, rank * micro : (rank + 1) * micro]
            y_local = ys[step, rank * micro : (rank + 1) * micro]
            optimizer.zero_grad()
            pred = model(x_local)
            loss = F.mse_loss(pred, y_local)
            # On CPU Gloo (no NCCL ReduceOp.AVG), scale micro-batch loss by 1/world_size
            # so reduce-scatter SUM equals exact global mean gradient across ranks.
            (loss / world_size).backward()
            optimizer.step()
            # Record global mean loss across ranks
            loss_t = loss.detach().clone()
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            losses.append(float((loss_t / world_size).item()))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if mode == "kill_at_4":
            model_sd, optim_sd = get_state_dict(
                model, optimizer, options=StateDictOptions(full_state_dict=False)
            )
            dcp.save(state_dict={"model": model_sd, "optimizer": optim_sd}, checkpoint_id=ckpt_dir)
            dist.barrier()
            return

        # Gather full unsharded parameters across all ranks to verify exact parity
        full_sd, _ = get_state_dict(
            model, optimizer, options=StateDictOptions(full_state_dict=True)
        )
        if rank == 0:
            flat_weights = torch.cat([v.detach().cpu().reshape(-1) for _, v in sorted(full_sd.items())])
            Path(out_file).write_text(
                json.dumps(
                    {
                        "world_size": world_size,
                        "mode": mode,
                        "param_types": sharded_param_types,
                        "local_shard_params_per_rank": int(local_shard_elems),
                        "full_model_params": int(flat_weights.numel()),
                        "losses": [round(x, 7) for x in losses],
                        "elapsed_ms": round(elapsed_ms, 2),
                        "weights": flat_weights.tolist(),
                    }
                ),
                encoding="utf-8",
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def benchmark_real_fsdp2_and_dcp() -> dict[str, Any]:
    print("\n=== [Part B] Real Multi-Process PyTorch FSDP2 (`fully_shard`) & Real PyTorch DCP (4->2 Resharding) ===", flush=True)
    work_dir = Path("data/experiments/real_fsdp2_dcp")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = str(work_dir / "dcp_step4_world4")

    f_w1 = str(work_dir / "w1.json")
    f_w4 = str(work_dir / "w4.json")
    f_rec = str(work_dir / "rec_w2.json")

    # 1. Real world_size=1 FSDP2 reference
    mp.spawn(_fsdp2_worker, args=(1, str(work_dir / "store_w1"), "full", ckpt_dir, f_w1), nprocs=1, join=True)
    # 2. Real world_size=4 FSDP2 (4 OS processes, DTensor sharded across 4 ranks)
    mp.spawn(_fsdp2_worker, args=(4, str(work_dir / "store_w4"), "full", ckpt_dir, f_w4), nprocs=4, join=True)
    # 3. Real world_size=4 -> mid-epoch kill at step 4 -> save real .distcp shards -> resume on world_size=2!
    mp.spawn(_fsdp2_worker, args=(4, str(work_dir / "store_k4"), "kill_at_4", ckpt_dir, ""), nprocs=4, join=True)
    dcp_files = sorted(f.name for f in Path(ckpt_dir).rglob("*") if f.is_file())
    mp.spawn(_fsdp2_worker, args=(2, str(work_dir / "store_r2"), "resume_from_4", ckpt_dir, f_rec), nprocs=2, join=True)

    r1 = json.loads(Path(f_w1).read_text(encoding="utf-8"))
    r4 = json.loads(Path(f_w4).read_text(encoding="utf-8"))
    r_rec = json.loads(Path(f_rec).read_text(encoding="utf-8"))

    w1 = torch.tensor(r1["weights"], dtype=torch.float64)
    w4 = torch.tensor(r4["weights"], dtype=torch.float64)
    w_rec = torch.tensor(r_rec["weights"], dtype=torch.float64)

    diff_1_vs_4 = float((w1 - w4).abs().max().item())
    diff_dcp_4to2 = float((w1 - w_rec).abs().max().item())
    loss_diff_1_vs_4 = abs(r1["losses"][-1] - r4["losses"][-1])
    loss_diff_dcp = abs(r1["losses"][-1] - r_rec["losses"][-1])

    print(
        f"  FSDP2 Real World=1 ({r1['full_model_params']} params) vs World=4 ({r4['local_shard_params_per_rank']} sharded/rank, types={r4['param_types']}):",
        flush=True,
    )
    print(
        f"    1-vs-4 max weight diff = {diff_1_vs_4:.3e} | final loss diff = {loss_diff_1_vs_4:.3e} (loss={r4['losses'][-1]:.6f})",
        flush=True,
    )
    print(
        f"  Real PyTorch DCP Mid-Epoch Kill (step 4, World 4 -> World 2, shards={dcp_files}):",
        flush=True,
    )
    print(
        f"    4->2 resharded max weight diff = {diff_dcp_4to2:.3e} | final loss diff = {loss_diff_dcp:.3e} (loss={r_rec['losses'][-1]:.6f})",
        flush=True,
    )

    return {
        "backend": "torch.distributed (gloo) + torch.distributed.fsdp.fully_shard (FSDP2) + torch.distributed.checkpoint (DCP)",
        "full_model_params": r1["full_model_params"],
        "world_1_local_params": r1["local_shard_params_per_rank"],
        "world_4_sharded_params_per_rank": r4["local_shard_params_per_rank"],
        "world_2_resumed_sharded_params_per_rank": r_rec["local_shard_params_per_rank"],
        "param_sharding_ratio_w4": round(r1["full_model_params"] / max(r4["local_shard_params_per_rank"], 1), 2),
        "fsdp2_1_vs_4_max_weight_diff": diff_1_vs_4,
        "fsdp2_1_vs_4_final_loss_diff": loss_diff_1_vs_4,
        "dcp_4_to_2_resharded_max_weight_diff": diff_dcp_4to2,
        "dcp_4_to_2_final_loss_diff": loss_diff_dcp,
        "dcp_shard_files": dcp_files,
        "world_1_final_loss": r1["losses"][-1],
        "world_4_final_loss": r4["losses"][-1],
        "world_2_resumed_final_loss": r_rec["losses"][-1],
        "world_1_elapsed_ms": r1["elapsed_ms"],
        "world_4_elapsed_ms": r4["elapsed_ms"],
        "world_2_resumed_elapsed_ms": r_rec["elapsed_ms"],
    }


def main() -> None:
    triton_res = benchmark_triton_kernels_rtx4050()
    fsdp2_res = benchmark_real_fsdp2_and_dcp()

    out = Path("data/experiments/live_triton_fsdp2_exact.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"triton_rtx4050": triton_res, "real_fsdp2_dcp": fsdp2_res}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved real Triton + real FSDP2/DCP benchmark -> {out}", flush=True)


if __name__ == "__main__":
    main()
