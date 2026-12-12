"""4-bit NF4 QLoRA + 4-Expert MoLE SFT and GRPO Citation-Grounding Alignment Trainer.

Designed to fit comfortably inside a 6 GB VRAM GPU (e.g. RTX 4050 Laptop GPU) using
4-bit NF4 double-quantization, micro-batch=1, gradient checkpointing, and Group Relative
Policy Optimization (GRPO) whose verifiable reward comes directly from EvoGraph's
`OutputGroundingVerifier` + prose fluency checks (zero raw ALL_CAPS relation leakage).
"""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, Field

from evograph.graph.ontology import EvolutionaryEdge, GraphNode, PaperChunk
from evograph.guardrails.grounding import OutputGroundingVerifier
from evograph.serving.schemas import GroundedAnswerOutput
from evograph.training.mole import MoLEConfig, build_torch_mole_linear

_RAW_RELATION_RE = re.compile(
    r"\b(EXTENDS_METHOD|REFUTES_CLAIM|ADAPTS_THEORY_FROM|BRIDGES_TO|USES_METHOD|EVALUATES_ON)\b"
)
_INLINE_CITATION_RE = re.compile(r"\[\d+\]")


class QLoRAMoLETrainingConfig(BaseModel):
    """Memory-budgeted 4-bit QLoRA + MoLE + GRPO config targeting 6 GB consumer GPUs."""

    base_model: str = "Qwen/Qwen3-4B"
    quantization_bits: int = Field(default=4, ge=4, le=16)
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    compute_dtype: str = "bfloat16"
    micro_batch_size: int = Field(default=1, ge=1, le=16)
    gradient_accumulation_steps: int = Field(default=16, ge=1, le=128)
    gradient_checkpointing: bool = True
    max_seq_len: int = Field(default=2048, ge=256, le=16384)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    grpo_group_size: int = Field(default=4, ge=2, le=16)
    grpo_kl_beta: float = Field(default=0.04, ge=0.0, le=1.0)
    mole: MoLEConfig = Field(default_factory=MoLEConfig)

    def estimated_vram_gb(self) -> float:
        """Estimate peak VRAM footprint in GB for Qwen3-4B QLoRA + 4-expert MoLE."""
        # 4B params @ 4-bit NF4 ≈ 2.2 GB weights + ~1.1 GB activations/KV + ~0.8 GB LoRA/optimizer
        base_gb = 2.2 if self.quantization_bits == 4 else 8.0
        lora_gb = 0.12 * self.mole.num_experts * (self.mole.lora_rank / 16.0)
        act_gb = 0.75 * self.micro_batch_size * (0.55 if self.gradient_checkpointing else 1.4)
        return round(base_gb + lora_gb + act_gb, 2)


class GRPORewardBreakdown(BaseModel):
    """Decomposed verifiable reward for a single candidate synthesis rollout."""

    grounding_score: float = Field(..., ge=0.0, le=1.0)
    prose_fluency_score: float = Field(..., ge=0.0, le=1.0)
    abstention_accuracy: float = Field(..., ge=0.0, le=1.0)
    composite_reward: float = Field(..., ge=0.0, le=1.0)
    raw_relation_leakage_count: int = Field(default=0, ge=0)
    inline_citation_count: int = Field(default=0, ge=0)


class GRPOAlignmentStepReport(BaseModel):
    """Diagnostics returned by one GRPO alignment update on the MoLE routing/LoRA head."""

    group_size: int
    rewards: list[float]
    advantages: list[float]
    policy_loss: float
    aux_load_balance_loss: float
    total_loss: float
    mean_reward: float
    device: str


class GRPORewardCalculator:
    """Verifiable reward model combining graph grounding, natural prose quality, & abstention."""

    def __init__(
        self,
        *,
        grounding_verifier: OutputGroundingVerifier | None = None,
        grounding_weight: float = 0.45,
        prose_weight: float = 0.35,
        abstention_weight: float = 0.20,
    ) -> None:
        self._verifier = grounding_verifier or OutputGroundingVerifier(
            min_grounding_score=0.75, enable_nli_model=False
        )
        self._w_ground = grounding_weight
        self._w_prose = prose_weight
        self._w_abstain = abstention_weight

    def score_candidate(
        self,
        candidate: GroundedAnswerOutput,
        retrieved_nodes: list[GraphNode],
        retrieved_edges: list[EvolutionaryEdge],
        *,
        retrieved_chunks: list[PaperChunk] | None = None,
        should_abstain: bool = False,
    ) -> GRPORewardBreakdown:
        verification = self._verifier.verify(
            candidate,
            retrieved_nodes,
            retrieved_edges,
            retrieved_chunks=retrieved_chunks,
        )
        grounding = verification.grounding_score

        # Prose fluency: reward natural prose + inline citations, penalize raw enum leakage.
        leakage = len(_RAW_RELATION_RE.findall(candidate.answer))
        inline_cites = len(_INLINE_CITATION_RE.findall(candidate.answer))
        word_count = len(candidate.answer.split())

        if candidate.abstained:
            prose = 1.0 if leakage == 0 and word_count >= 6 else 0.5
        else:
            length_bonus = 0.40 if word_count >= 25 else (0.20 if word_count >= 10 else 0.05)
            cite_bonus = 0.30 if inline_cites >= 1 else 0.0
            structure_bonus = 0.30 if ("." in candidate.answer and leakage == 0) else 0.10
            leakage_penalty = min(0.60, 0.25 * leakage)
            prose = max(
                0.0, min(1.0, length_bonus + cite_bonus + structure_bonus - leakage_penalty)
            )

        # Abstention calibration accuracy
        if should_abstain:
            abstain_acc = 1.0 if candidate.abstained else 0.0
        else:
            abstain_acc = 0.0 if candidate.abstained else (1.0 if candidate.citations else 0.4)

        composite = max(
            0.0,
            min(
                1.0,
                self._w_ground * grounding + self._w_prose * prose + self._w_abstain * abstain_acc,
            ),
        )
        return GRPORewardBreakdown(
            grounding_score=round(grounding, 4),
            prose_fluency_score=round(prose, 4),
            abstention_accuracy=round(abstain_acc, 4),
            composite_reward=round(composite, 4),
            raw_relation_leakage_count=leakage,
            inline_citation_count=inline_cites,
        )


def compute_grpo_group_advantages(rewards: list[float], *, eps: float = 1e-6) -> list[float]:
    """Compute Group Relative Policy Optimization (GRPO) standardized advantages.

    For a group of G candidate rollouts with scalar rewards r_1, ..., r_G:
        A_i = (r_i - mean(r)) / (std(r) + eps)
    """
    if not rewards:
        raise ValueError("rewards must be non-empty.")
    mean_r = sum(rewards) / len(rewards)
    variance = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(variance)
    if std_r < 1e-12:
        return [0.0 for _ in rewards]
    return [round((r - mean_r) / (std_r + eps), 6) for r in rewards]


def run_grpo_mole_alignment_step(
    rewards: list[float],
    *,
    config: QLoRAMoLETrainingConfig | None = None,
    hidden_dim: int = 64,
    seq_len: int = 16,
    device: str | None = None,
) -> GRPOAlignmentStepReport:
    """Run one verifiable GRPO policy-gradient update step on a live PyTorch `MoLELinear` head.

    Demonstrates end-to-end differentiable GRPO advantage weighting combined with Switch
    load-balancing loss across the 4 domain LoRA experts.
    """
    import torch
    import torch.nn.functional as F  # noqa: N812

    cfg = config or QLoRAMoLETrainingConfig()
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    advantages = compute_grpo_group_advantages(rewards)
    group_size = len(rewards)

    torch.manual_seed(42)
    mole_head: Any = build_torch_mole_linear(hidden_dim, hidden_dim, cfg.mole).to(resolved_device)
    optimizer = torch.optim.AdamW(
        [p for p in mole_head.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
    )

    hidden_states = torch.randn(
        (group_size, seq_len, hidden_dim), device=resolved_device, dtype=torch.float32
    )
    adv_tensor = torch.tensor(advantages, device=resolved_device, dtype=torch.float32)

    optimizer.zero_grad()
    logits, aux_loss = mole_head(hidden_states)
    # Sequence-level log-probability proxy under the MoLE projection head
    log_probs = F.log_softmax(logits, dim=-1).mean(dim=(-1, -2))
    # GRPO surrogate loss: maximize E[A_i * log_pi_i] - beta * KL_proxy
    kl_proxy = (log_probs**2).mean() * 0.01
    policy_loss = -(adv_tensor * log_probs).mean() + cfg.grpo_kl_beta * kl_proxy
    total_loss = policy_loss + aux_loss
    total_loss.backward()
    optimizer.step()

    return GRPOAlignmentStepReport(
        group_size=group_size,
        rewards=[round(r, 4) for r in rewards],
        advantages=advantages,
        policy_loss=round(float(policy_loss.item()), 6),
        aux_load_balance_loss=round(float(aux_loss.item()), 6),
        total_loss=round(float(total_loss.item()), 6),
        mean_reward=round(sum(rewards) / len(rewards), 4),
        device=resolved_device,
    )


def build_qlora_peft_recipe(
    config: QLoRAMoLETrainingConfig | None = None,
    *,
    dataset_path: str = "data/experiments/synthetic_trajectories.jsonl",
    output_dir: str = "checkpoints/evograph-qwen3-qlora",
) -> dict[str, Any]:
    """Return a ready-to-execute 4-bit NF4 QLoRA + PEFT recipe calibrated for 6 GB VRAM GPUs.

    Detects whether `peft`, `bitsandbytes`, and CUDA are installed locally so callers can
    either launch live QLoRA fine-tuning immediately or inspect the exact parameter budget.
    """
    import importlib.util

    cfg = config or QLoRAMoLETrainingConfig()
    peft_ok = importlib.util.find_spec("peft") is not None
    bnb_ok = importlib.util.find_spec("bitsandbytes") is not None
    trl_ok = importlib.util.find_spec("trl") is not None

    return {
        "base_model": cfg.base_model,
        "dataset_path": dataset_path,
        "output_dir": output_dir,
        "estimated_vram_gb": cfg.estimated_vram_gb(),
        "bitsandbytes_config": {
            "load_in_4bit": cfg.quantization_bits == 4,
            "bnb_4bit_quant_type": cfg.bnb_4bit_quant_type,
            "bnb_4bit_use_double_quant": cfg.bnb_4bit_use_double_quant,
            "bnb_4bit_compute_dtype": cfg.compute_dtype,
        },
        "lora_config": {
            "r": cfg.mole.lora_rank,
            "lora_alpha": int(cfg.mole.lora_alpha),
            "lora_dropout": 0.05,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            "task_type": "CAUSAL_LM",
        },
        "training_args": {
            "per_device_train_batch_size": cfg.micro_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "gradient_checkpointing": cfg.gradient_checkpointing,
            "learning_rate": cfg.learning_rate,
            "max_seq_length": cfg.max_seq_len,
            "bf16": cfg.compute_dtype == "bfloat16",
            "optim": "paged_adamw_8bit",
        },
        "local_runtime_ready": peft_ok and bnb_ok,
        "installed_libraries": {
            "peft": peft_ok,
            "bitsandbytes": bnb_ok,
            "trl": trl_ok,
        },
    }


def export_ollama_modelfile(
    *,
    base_model: str = "qwen3:4b",
    adapter_path: str | None = None,
    output_path: str | None = None,
) -> str:
    """Generate an Ollama `Modelfile` with EvoGraph's scholarly prompt and optional LoRA."""
    lines = [
        f"FROM {base_model}",
    ]
    if adapter_path:
        lines.append(f"ADAPTER {adapter_path}")
    lines.extend(
        [
            "PARAMETER temperature 0.2",
            "PARAMETER num_ctx 8192",
            'SYSTEM """You are EvoGraph, a scientific research-evolution reasoning engine spanning '
            "Mechanistic Interpretability, GraphML, and Causal AI. Synthesize fluent scholarly "
            "Markdown prose with numbered inline citations [1], [2]. Never output raw snake_case "
            "entity IDs or ALL_CAPS relation enums in prose. Abstain cleanly when retrieved "
            'evidence does not support an answer."""',
        ]
    )
    content = "\n".join(lines) + "\n"
    if output_path:
        from pathlib import Path

        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    return content
