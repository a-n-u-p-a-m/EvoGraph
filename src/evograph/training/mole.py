"""Custom Mixture of LoRA Experts (MoLE) with learned Top-k Router & Load-Balancing Loss.

Adapts Qwen3-4B/8B with 4 specialized domain experts:
  0: mech_interp   (Mechanistic Interpretability)
  1: graph_ml      (GraphML)
  2: causal_ai     (Causal AI)
  3: bridge_cypher (Cross-Domain Bridge Synthesis & NL2Cypher)
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

MOLE_EXPERT_NAMES: tuple[str, ...] = (
    "mech_interp",
    "graph_ml",
    "causal_ai",
    "bridge_cypher",
)


class MoLEConfig(BaseModel):
    """Hyperparameters for the 4-expert Mixture of LoRA Experts (MoLE) architecture."""

    base_model: str = "Qwen/Qwen3-4B"
    num_experts: int = Field(default=4, ge=2, le=16)
    top_k: int = Field(default=2, ge=1, le=4)
    lora_rank: int = Field(default=16, ge=4, le=128)
    lora_alpha: float = Field(default=32.0, gt=0.0)
    aux_load_balance_coef: float = Field(default=0.01, ge=0.0, le=1.0)
    expert_names: list[str] = Field(default_factory=lambda: list(MOLE_EXPERT_NAMES))


class MoLERoutingStats(BaseModel):
    """Diagnostics verifying balanced expert utilization without router collapse."""

    expert_fractions: list[float]
    mean_router_probs: list[float]
    aux_load_balance_loss: float
    normalized_entropy: float


def compute_topk_routing_and_aux_loss_python(
    router_logits: list[list[float]],
    *,
    top_k: int = 2,
) -> tuple[list[list[tuple[int, float]]], MoLERoutingStats]:
    """Exact pure-Python reference for Top-k softmax gating + Switch load-balancing loss.

    Switch Transformer auxiliary loss:
        L_aux = N * sum_{i=1}^{N} f_i * P_i
    where f_i is the fraction of tokens routed to expert i (within top-k) and P_i is the
    mean softmax routing probability assigned to expert i. At perfect uniform routing
    (f_i = P_i = 1/N for all i), L_aux achieves its theoretical minimum of 1.0 (before coef).
    """
    if not router_logits:
        raise ValueError("router_logits must be non-empty.")
    num_tokens = len(router_logits)
    num_experts = len(router_logits[0])
    if top_k < 1 or top_k > num_experts:
        raise ValueError(f"top_k={top_k} must satisfy 1 <= top_k <= num_experts={num_experts}.")

    selected_routes: list[list[tuple[int, float]]] = []
    prob_sums = [0.0] * num_experts
    dispatch_counts = [0.0] * num_experts

    for token_logits in router_logits:
        max_l = max(token_logits)
        exps = [math.exp(x - max_l) for x in token_logits]
        denom = sum(exps)
        probs = [e / denom for e in exps]

        for i, p in enumerate(probs):
            prob_sums[i] += p

        ranked = sorted(range(num_experts), key=lambda i: probs[i], reverse=True)
        chosen = ranked[:top_k]
        chosen_prob_sum = sum(probs[i] for i in chosen)
        norm_weights = [(i, probs[i] / max(chosen_prob_sum, 1e-12)) for i in chosen]
        selected_routes.append(norm_weights)

        for i in chosen:
            dispatch_counts[i] += 1.0 / top_k

    f_i = [c / num_tokens for c in dispatch_counts]
    p_i = [s / num_tokens for s in prob_sums]
    aux_loss = num_experts * sum(fi * pi for fi, pi in zip(f_i, p_i, strict=True))

    entropy = -sum(fi * math.log(max(fi, 1e-12)) for fi in f_i if fi > 0.0)
    norm_entropy = entropy / math.log(num_experts) if num_experts > 1 else 1.0

    stats = MoLERoutingStats(
        expert_fractions=[round(x, 6) for x in f_i],
        mean_router_probs=[round(x, 6) for x in p_i],
        aux_load_balance_loss=round(aux_loss, 6),
        normalized_entropy=round(max(0.0, min(1.0, norm_entropy)), 6),
    )
    return selected_routes, stats


def build_torch_mole_linear(
    in_features: int,
    out_features: int,
    config: MoLEConfig | None = None,
) -> Any:
    """Construct a PyTorch `MoLELinear` module with 4 LoRA experts + learned Top-k router."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F  # noqa: N812

    cfg = config or MoLEConfig()

    class MoLELinear(nn.Module):
        """Frozen base linear layer augmented with N sparse LoRA experts & Top-k router."""

        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.scaling = cfg.lora_alpha / cfg.lora_rank
            self.base = nn.Linear(in_features, out_features, bias=False)
            self.base.weight.requires_grad_(False)

            self.router = nn.Linear(in_features, cfg.num_experts, bias=False)
            self.lora_a = nn.ParameterList(
                [
                    nn.Parameter(torch.empty(cfg.lora_rank, in_features))
                    for _ in range(cfg.num_experts)
                ]
            )
            self.lora_b = nn.ParameterList(
                [
                    nn.Parameter(torch.zeros(out_features, cfg.lora_rank))
                    for _ in range(cfg.num_experts)
                ]
            )
            for a_param in self.lora_a:
                nn.init.kaiming_uniform_(a_param, a=math.sqrt(5))

        def forward(self, x: Any) -> tuple[Any, Any]:
            # x: [..., in_features]
            orig_shape = x.shape[:-1]
            flat_x = x.reshape(-1, x.shape[-1])

            base_out = self.base(flat_x)
            logits = self.router(flat_x)
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)

            topk_vals, topk_idx = torch.topk(probs, k=self.cfg.top_k, dim=-1)
            topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(
                flat_x.dtype
            )

            # Switch-style auxiliary load-balancing loss across all tokens
            one_hot = F.one_hot(topk_idx, num_classes=self.cfg.num_experts).float().mean(dim=1)
            f_i = one_hot.mean(dim=0)
            p_i = probs.mean(dim=0)
            aux_loss = self.cfg.num_experts * torch.sum(f_i * p_i) * self.cfg.aux_load_balance_coef

            delta = torch.zeros_like(base_out)
            for k_pos in range(self.cfg.top_k):
                expert_ids = topk_idx[:, k_pos]
                weights = topk_weights[:, k_pos].unsqueeze(-1)
                for e_idx in range(self.cfg.num_experts):
                    mask = expert_ids == e_idx
                    if not mask.any():
                        continue
                    x_e = flat_x[mask]
                    lora_out = F.linear(F.linear(x_e, self.lora_a[e_idx]), self.lora_b[e_idx])
                    delta[mask] += weights[mask] * (lora_out * self.scaling)

            out = (base_out + delta).reshape(*orig_shape, -1)
            return out, aux_loss

    return MoLELinear()
