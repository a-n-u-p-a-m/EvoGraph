"""Distributed Training (Ray Train + PyTorch FSDP2) & Fault-Tolerant DCP Checkpointing.

Implements:
- Strategy-swappable FSDP2 sharding configs (`reshard_after_forward` True/False,
  `bf16` params + `fp32` gradient reduce-scatter, QLoRA vs BF16 FSDP2).
- PyTorch DCP (`torch.distributed.checkpoint`) save/resume adapter + deterministic JSON
  checkpoint simulator for Layer 2 mid-epoch worker-kill recovery & 1-vs-N parity tests.
- MLflow Model Registry + AWS S3 promotion manifest builder for vLLM Multi-LoRA serving.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class FSDP2Config(BaseModel):
    """Strategy configuration for PyTorch FSDP2 (`fully_shard` / DTensor) training runs."""

    name: str
    param_dtype: Literal["bf16", "fp16", "nf4_qlora"] = "bf16"
    reduce_dtype: Literal["fp32", "bf16"] = "fp32"
    reshard_after_forward: bool = True
    use_liger_kernel: bool = True
    use_custom_triton_swiglu: bool = True
    checkpoint_every_n_steps: int = Field(default=50, ge=1)
    s3_checkpoint_uri: str = "s3://evograph-artifacts-dev/dcp/"


class ShardingStrategy(ABC):
    """Strategy pattern encapsulating swappable FSDP2 sharding & mixed-precision policies."""

    @property
    @abstractmethod
    def config(self) -> FSDP2Config: ...

    def apply_fsdp2(self, model: Any) -> Any:
        """Apply PyTorch FSDP2 `fully_shard` with MixedPrecisionPolicy when torch >= 2.5."""
        import torch
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        cfg = self.config
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16 if cfg.param_dtype != "fp16" else torch.float16,
            reduce_dtype=torch.float32 if cfg.reduce_dtype == "fp32" else torch.bfloat16,
        )
        for layer in getattr(model, "layers", []):
            fully_shard(
                layer,
                mp_policy=mp_policy,
                reshard_after_forward=cfg.reshard_after_forward,
            )
        fully_shard(
            model,
            mp_policy=mp_policy,
            reshard_after_forward=cfg.reshard_after_forward,
        )
        return model


class FullShardBF16Strategy(ShardingStrategy):
    """ZeRO-3 equivalent FSDP2: bf16 params + fp32 reduce-scatter + reshard_after_forward=True."""

    @property
    def config(self) -> FSDP2Config:
        return FSDP2Config(
            name="bf16_fsdp2_full_shard",
            param_dtype="bf16",
            reduce_dtype="fp32",
            reshard_after_forward=True,
        )


class HybridZero2BF16Strategy(ShardingStrategy):
    """ZeRO-2 equivalent FSDP2: keeps unsharded weights post-forward for higher throughput."""

    @property
    def config(self) -> FSDP2Config:
        return FSDP2Config(
            name="bf16_fsdp2_no_reshard",
            param_dtype="bf16",
            reduce_dtype="fp32",
            reshard_after_forward=False,
        )


class QLoRAFSDP2Strategy(ShardingStrategy):
    """NF4 quantized base weights + BF16 LoRA/MoLE adapters under FSDP2."""

    @property
    def config(self) -> FSDP2Config:
        return FSDP2Config(
            name="qlora_nf4_fsdp2",
            param_dtype="nf4_qlora",
            reduce_dtype="fp32",
            reshard_after_forward=True,
        )


class DistributedCheckpointState(BaseModel):
    """Serializable fault-tolerant distributed training state (DCP parity representation)."""

    epoch: int
    step: int
    weights: list[float]
    optimizer_m: list[float]
    last_loss: float
    world_size: int


class DCPCheckpointManager:
    """Saves and restores distributed training checkpoints (PyTorch DCP or portable JSON)."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_portable(self, state: DistributedCheckpointState) -> Path:
        ckpt_path = self.checkpoint_dir / f"step_{state.step:06d}.dcp.json"
        tmp_path = self.checkpoint_dir / f"step_{state.step:06d}.dcp.tmp"
        tmp_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(ckpt_path)  # Atomic rename prevents corrupted partial checkpoints
        return ckpt_path

    def load_latest_portable(self) -> DistributedCheckpointState | None:
        files = sorted(self.checkpoint_dir.glob("step_*.dcp.json"))
        if not files:
            return None
        return DistributedCheckpointState.model_validate_json(files[-1].read_text(encoding="utf-8"))

    def save_torch_dcp(self, model: Any, optimizer: Any, step: int) -> Path:
        """Save sharded DTensor state via `torch.distributed.checkpoint.save`."""
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict

        target_dir = self.checkpoint_dir / f"dcp_step_{step:06d}"
        model_sd, optim_sd = get_state_dict(model, optimizer)
        dcp.save(
            state_dict={"model": model_sd, "optimizer": optim_sd}, checkpoint_id=str(target_dir)
        )
        return target_dir

    def load_torch_dcp(self, model: Any, optimizer: Any, checkpoint_path: str | Path) -> None:
        """Restore sharded DTensor state cleanly even if world_size changed after worker kill."""
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        model_sd, optim_sd = get_state_dict(model, optimizer)
        state: dict[str, Any] = {"model": model_sd, "optimizer": optim_sd}
        dcp.load(state_dict=state, checkpoint_id=str(checkpoint_path))
        set_state_dict(
            model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"]
        )


def simulate_data_parallel_training_run(
    dataset: list[tuple[list[float], float]],
    *,
    initial_weights: list[float],
    world_size: int = 1,
    lr: float = 0.05,
    checkpoint_manager: DCPCheckpointManager | None = None,
    kill_after_step: int | None = None,
) -> tuple[list[float], list[float]]:
    """Deterministic 1-vs-N worker data-parallel training simulator with FP32 gradient all-reduce.

    Used by Pyramid Layer 2 tests to prove:
    1. Exact 1-worker vs N-worker loss & weight parity under identical global batch size.
    2. Bit-exact mid-epoch worker-kill recovery from DCP checkpoints.
    """
    if world_size < 1:
        raise ValueError("world_size must be >= 1.")

    weights = list(initial_weights)
    losses: list[float] = []
    start_step = 0

    if checkpoint_manager is not None:
        restored = checkpoint_manager.load_latest_portable()
        if restored is not None:
            weights = list(restored.weights)
            start_step = restored.step

    global_batch_size = max(world_size, 4)
    total_steps = len(dataset) // global_batch_size

    for step in range(start_step, total_steps):
        batch = dataset[step * global_batch_size : (step + 1) * global_batch_size]
        # Partition global batch across `world_size` workers, compute local grads, then
        # perform exact FP32 reduce-scatter / all-reduce mean across ranks.
        rank_grads: list[list[float]] = []
        rank_losses: list[float] = []
        chunk_size = len(batch) // world_size

        for rank in range(world_size):
            shard = batch[rank * chunk_size : (rank + 1) * chunk_size]
            grad = [0.0] * len(weights)
            shard_loss = 0.0
            for x_vec, y_true in shard:
                pred = sum(w * x for w, x in zip(weights, x_vec, strict=True))
                err = pred - y_true
                shard_loss += 0.5 * err * err
                for j, x_val in enumerate(x_vec):
                    grad[j] += err * x_val
            rank_grads.append([g / len(shard) for g in grad])
            rank_losses.append(shard_loss / len(shard))

        # FP32 all-reduce average across all N workers
        mean_grad = [sum(rg[j] for rg in rank_grads) / world_size for j in range(len(weights))]
        mean_loss = sum(rank_losses) / world_size
        losses.append(mean_loss)

        weights = [w - lr * g for w, g in zip(weights, mean_grad, strict=True)]

        completed_step = step + 1
        if checkpoint_manager is not None:
            checkpoint_manager.save_portable(
                DistributedCheckpointState(
                    epoch=1,
                    step=completed_step,
                    weights=weights,
                    optimizer_m=[0.0] * len(weights),
                    last_loss=mean_loss,
                    world_size=world_size,
                )
            )
        if kill_after_step is not None and completed_step == kill_after_step:
            raise RuntimeError(f"Simulated mid-epoch worker kill at step {completed_step}.")

    return weights, losses
