# ruff: noqa: E501
"""Step 4: 5-Seed Parameter-Matched MoLE Ablation + torch.compile vs Triton vs Eager SwiGLU Benchmark.

Part A (Parameter-Matched MoLE Ablation, 5 Seeds, 95% CIs on RTX 4050):
  Compares 4 controlled variants over 5 random seeds on `BAAI/bge-small-en-v1.5` trajectory vectors:
    1. `dense_lora_r16`          (12,288 trainable params — small baseline)
    2. `dense_lora_r66_matched`  (50,688 trainable params — EXACT parameter match to 4-expert MoLE!)
    3. `mole_4expert_frozen_uni` (49,152 adapter params, frozen uniform [0.25, 0.25, 0.25, 0.25] router)
    4. `mole_4expert_learned_k2` (50,688 trainable params, learned Top-2 router + Switch aux loss)

Part B (`torch.compile` Baseline vs Eager vs Custom `@triton.jit` SwiGLU on RTX 4050 SM 8.9):
  Benchmarks PyTorch Eager, `torch.compile(mode="default")` (Inductor/Triton codegen), and custom
  `@triton.jit` SwiGLU Forward & Forward+Backward Autograd at `8192 x 2048` BF16.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from evograph.ingestion.embeddings import DenseTransformerEmbedder
from evograph.kernels.swiglu_triton import fused_swiglu_autograd, fused_swiglu_triton
from evograph.training import MoLEConfig, build_torch_mole_linear


def _mean_ci95(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    m = statistics.mean(vals)
    if n < 2:
        return {"mean": round(m, 6), "std": 0.0, "ci95_half": 0.0}
    sd = statistics.stdev(vals)
    # t_{0.975, df=4} = 2.776 for n=5
    t_crit = 2.776 if n == 5 else 1.96
    half = t_crit * sd / math.sqrt(n)
    return {
        "mean": round(m, 6),
        "std": round(sd, 6),
        "ci95_low": round(m - half, 6),
        "ci95_high": round(m + half, 6),
    }


def run_5seed_param_matched_mole() -> dict[str, Any]:
    print("\n=== [4A] 5-Seed Parameter-Matched MoLE Ablation on RTX 4050 (BGE 384d Vectors) ===", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = DenseTransformerEmbedder("BAAI/bge-small-en-v1.5", local_files_only=True)
    traj_path = Path("data/training/synthetic_trajectories.jsonl")
    records = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line]
    dim = embedder.dimension

    x_list = [embedder.embed(r["messages"][0]["content"]) for r in records]
    y_list = [embedder.embed(r["messages"][1]["content"]) for r in records]
    x_all = torch.tensor(x_list, dtype=torch.float32, device=device)
    y_all = torch.tensor(y_list, dtype=torch.float32, device=device)

    seeds = [7, 19, 42, 101, 2026]
    n_total = len(records)
    epochs = 100

    class DenseLoRA(nn.Module):
        def __init__(self, d: int, r: int) -> None:
            super().__init__()
            self.base = nn.Linear(d, d, bias=False)
            self.base.weight.requires_grad_(False)
            self.a = nn.Parameter(torch.randn(d, r) * 0.04)
            self.b = nn.Parameter(torch.zeros(r, d))
            self.scale = 32.0 / r

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.base(x) + ((x @ self.a) @ self.b) * self.scale, torch.tensor(0.0, device=x.device)

    class FrozenUniformMoLE(nn.Module):
        """Identical 4-expert LoRA architecture with a frozen uniform 0.25 router (no learned routing)."""

        def __init__(self, d: int, num_experts: int = 4, r: int = 16) -> None:
            super().__init__()
            self.base = nn.Linear(d, d, bias=False)
            self.base.weight.requires_grad_(False)
            self.a = nn.ParameterList([nn.Parameter(torch.randn(d, r) * 0.04) for _ in range(num_experts)])
            self.b = nn.ParameterList([nn.Parameter(torch.zeros(r, d)) for _ in range(num_experts)])
            self.scale = 32.0 / r
            self.num_experts = num_experts

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            delta = torch.zeros_like(x)
            w = 1.0 / self.num_experts
            for i in range(self.num_experts):
                delta = delta + w * (((x @ self.a[i]) @ self.b[i]) * self.scale)
            return self.base(x) + delta, torch.tensor(0.0, device=x.device)

    variant_names = [
        "dense_lora_r16",
        "dense_lora_r66_param_matched",
        "mole_4expert_frozen_uniform",
        "mole_4expert_learned_top2",
    ]
    results_by_var: dict[str, dict[str, list[float]]] = {
        v: {"val_mse": [], "val_cos": [], "train_ms": []} for v in variant_names
    }
    param_counts: dict[str, int] = {}

    for seed in seeds:
        # Stratified/shuffled 80/20 split per seed
        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(n_total, generator=gen).to(device)
        split = int(0.8 * n_total)
        tr_idx, va_idx = perm[:split], perm[split:]
        x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
        x_va, y_va = x_all[va_idx], y_all[va_idx]

        # Shared frozen base matrix across all 4 variants for strictly controlled comparison!
        torch.manual_seed(seed)
        shared_base_w = torch.randn((dim, dim), device=device) * (1.0 / math.sqrt(dim))

        for vname in variant_names:
            torch.manual_seed(seed)
            if vname == "dense_lora_r16":
                mod: nn.Module = DenseLoRA(dim, r=16).to(device)
            elif vname == "dense_lora_r66_param_matched":
                # 2 * 384 * 66 = 50,688 trainable params — exact match to 4-expert MoLE (4*2*384*16 + 384*4 = 50,688)!
                mod = DenseLoRA(dim, r=66).to(device)
            elif vname == "mole_4expert_frozen_uniform":
                mod = FrozenUniformMoLE(dim, num_experts=4, r=16).to(device)
            else:
                cfg = MoLEConfig(num_experts=4, top_k=2, lora_rank=16, lora_alpha=32.0, aux_load_balance_coef=0.05)
                mod = build_torch_mole_linear(dim, dim, cfg).to(device)

            with torch.no_grad():
                mod.base.weight.copy_(shared_base_w)  # type: ignore[union-attr]
            param_counts[vname] = sum(p.numel() for p in mod.parameters() if p.requires_grad)

            opt = torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad], lr=3e-3)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(epochs):
                opt.zero_grad()
                pred, aux = mod(x_tr)
                loss = F.mse_loss(pred, y_tr) + aux
                loss.backward()
                opt.step()
            if device == "cuda":
                torch.cuda.synchronize()
            train_ms = (time.perf_counter() - t0) * 1000.0

            with torch.no_grad():
                vpred, _ = mod(x_va)
                vmse = float(F.mse_loss(vpred, y_va).item())
                vcos = float(F.cosine_similarity(vpred, y_va, dim=-1).mean().item())
            results_by_var[vname]["val_mse"].append(vmse)
            results_by_var[vname]["val_cos"].append(vcos)
            results_by_var[vname]["train_ms"].append(train_ms)

    summary_rows: list[dict[str, Any]] = []
    for vname in variant_names:
        mse_ci = _mean_ci95(results_by_var[vname]["val_mse"])
        cos_ci = _mean_ci95(results_by_var[vname]["val_cos"])
        ms_ci = _mean_ci95(results_by_var[vname]["train_ms"])
        row = {
            "variant": vname,
            "trainable_params": param_counts[vname],
            "seeds": seeds,
            "val_mse": mse_ci,
            "val_cosine_sim": cos_ci,
            "train_time_ms": ms_ci,
        }
        summary_rows.append(row)
        print(
            f"  {vname:30s} (params={param_counts[vname]:6d}) "
            f"| val_MSE={mse_ci['mean']:.6f} +/- {mse_ci['std']:.6f} "
            f"| val_Cos={cos_ci['mean']:.4f} [{cos_ci['ci95_low']:.4f},{cos_ci['ci95_high']:.4f}] "
            f"| {ms_ci['mean']:6.1f}ms",
            flush=True,
        )

    return {"num_trajectories": n_total, "seeds": seeds, "variants": summary_rows}


def run_torch_compile_vs_triton_swiglu() -> dict[str, Any]:
    print("\n=== [4B] SwiGLU Benchmark: PyTorch Eager vs `torch.compile` (Inductor) vs Custom `@triton.jit` ===", flush=True)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    batch_tokens, hidden_dim, dtype = 8192, 2048, torch.bfloat16
    torch.manual_seed(42)
    gate = torch.randn((batch_tokens, hidden_dim), device=device, dtype=dtype)
    up = torch.randn((batch_tokens, hidden_dim), device=device, dtype=dtype)
    grad_out = torch.randn((batch_tokens, hidden_dim), device=device, dtype=dtype)

    def _eager(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return F.silu(g) * u

    compiled_fn: Any = None
    compile_error: str | None = None
    try:
        compiled_fn = torch.compile(_eager)
        # Trigger compilation on CUDA
        _ = compiled_fn(gate, up)
        torch.cuda.synchronize()
    except Exception as exc:
        compile_error = f"{type(exc).__name__}: {exc}"
        compiled_fn = None
        print(f"  [torch.compile note] Native Windows Inductor failed ({compile_error[:160]}); will fallback/report cleanly.", flush=True)

    def _bench_fwd(fn: Any, label: str, iters: int = 80) -> dict[str, Any]:
        for _ in range(10):
            y = fn(gate, up)
        torch.cuda.synchronize()
        del y
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn(gate, up)
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-9)
        extra_mb = (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)
        res = {
            "backend": label,
            "tokens_per_sec": round((batch_tokens * iters) / dt, 1),
            "ms_per_iter": round((dt / iters) * 1000.0, 4),
            "peak_extra_hbm_mb": round(extra_mb, 2),
        }
        print(
            f"  FWD {label:26s} | {res['tokens_per_sec']:12.1f} tok/s | {res['ms_per_iter']:.4f} ms | extra_HBM={res['peak_extra_hbm_mb']:.2f} MB",
            flush=True,
        )
        return res

    def _bench_fwdbwd(fn: Any, label: str, iters: int = 50) -> dict[str, Any]:
        g_in = gate.detach().clone().requires_grad_(True)
        u_in = up.detach().clone().requires_grad_(True)
        for _ in range(8):
            g_in.grad = None
            u_in.grad = None
            y = fn(g_in, u_in)
            y.backward(grad_out)
        torch.cuda.synchronize()
        del y
        g_in.grad = None
        u_in.grad = None
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            g_in.grad = None
            u_in.grad = None
            y = fn(g_in, u_in)
            y.backward(grad_out)
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-9)
        extra_mb = (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)
        res = {
            "backend": label,
            "tokens_per_sec": round((batch_tokens * iters) / dt, 1),
            "ms_per_iter": round((dt / iters) * 1000.0, 4),
            "peak_extra_hbm_mb": round(extra_mb, 2),
        }
        print(
            f"  FWD+BWD {label:22s} | {res['tokens_per_sec']:12.1f} tok/s | {res['ms_per_iter']:.4f} ms | extra_HBM={res['peak_extra_hbm_mb']:.2f} MB",
            flush=True,
        )
        return res

    fwd_rows = [_bench_fwd(_eager, "pytorch_eager_bf16")]
    fwdbwd_rows = [_bench_fwdbwd(_eager, "pytorch_eager_bf16")]

    if compiled_fn is not None:
        fwd_rows.append(_bench_fwd(compiled_fn, "torch_compile_inductor"))
        fwdbwd_rows.append(_bench_fwdbwd(compiled_fn, "torch_compile_inductor"))

    fwd_rows.append(
        _bench_fwd(lambda g, u: fused_swiglu_triton(g, u, block_size=1024), "custom_triton_bf16")
    )
    fwdbwd_rows.append(
        _bench_fwdbwd(
            lambda g, u: fused_swiglu_autograd(g, u, block_size=1024), "custom_triton_bf16"
        )
    )

    return {
        "gpu": gpu_name,
        "shape": [batch_tokens, hidden_dim],
        "dtype": "bfloat16",
        "torch_compile_active": compiled_fn is not None,
        "torch_compile_error": compile_error,
        "forward": fwd_rows,
        "forward_backward": fwdbwd_rows,
    }


def main() -> None:
    mole = run_5seed_param_matched_mole()
    swiglu = run_torch_compile_vs_triton_swiglu()
    out = Path("data/experiments/mole_matched_and_compile_exact.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"mole_5seed_param_matched": mole, "swiglu_compile_vs_triton": swiglu}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
