"""vLLM launch configuration builder and Track 4 serving experimentation sweep matrix."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class VLLMServerSpec(BaseModel):
    """Reproducible serving configuration for a vLLM OpenAI-compatible model server."""

    model: str = Field(..., min_length=1)
    served_model_name: str | None = None
    host: str = "0.0.0.0"
    port: int = Field(default=8001, ge=1, le=65535)
    dtype: Literal["auto", "bfloat16", "float16"] = "bfloat16"
    kv_cache_dtype: Literal["auto", "fp16", "fp8"] = "fp16"
    enable_prefix_caching: bool = True
    guided_decoding_backend: Literal["xgrammar", "outlines", "lm-format-enforcer"] = "xgrammar"
    speculative_method: Literal["off", "ngram", "draft"] = "ngram"
    num_speculative_tokens: int = Field(default=5, ge=1, le=16)
    ngram_prompt_lookup_max: int = Field(default=4, ge=1, le=16)
    draft_model: str | None = None
    enable_lora: bool = False
    max_loras: int = Field(default=4, ge=1, le=32)
    max_lora_rank: int = Field(default=32, ge=4, le=256)
    lora_modules: dict[str, str] = Field(default_factory=dict)
    gpu_memory_utilization: float = Field(default=0.88, gt=0.1, le=0.98)
    tensor_parallel_size: int = Field(default=1, ge=1, le=8)
    max_model_len: int = Field(default=16384, ge=512)
    max_num_seqs: int = Field(default=64, ge=1)

    @model_validator(mode="after")
    def _validate_speculative_and_lora(self) -> VLLMServerSpec:
        if self.speculative_method == "draft" and not self.draft_model:
            raise ValueError("draft_model must be set when speculative_method='draft'.")
        if self.lora_modules and not self.enable_lora:
            raise ValueError("enable_lora must be True when lora_modules are configured.")
        return self


def default_small_server_spec(enable_lora: bool = True) -> VLLMServerSpec:
    """Default fast-path Qwen3-4B server spec (Non-Thinking + Multi-LoRA ready)."""
    return VLLMServerSpec(
        model="Qwen/Qwen3-4B",
        served_model_name="Qwen/Qwen3-4B",
        port=8001,
        kv_cache_dtype="fp16",
        enable_prefix_caching=True,
        guided_decoding_backend="xgrammar",
        speculative_method="ngram",
        enable_lora=enable_lora,
        max_loras=4,
        max_lora_rank=32,
        gpu_memory_utilization=0.85,
        tensor_parallel_size=1,
        max_model_len=16384,
    )


def default_large_server_spec() -> VLLMServerSpec:
    """Default escalation Qwen3-30B-A3B MoE server spec (Thinking mode)."""
    return VLLMServerSpec(
        model="Qwen/Qwen3-30B-A3B",
        served_model_name="Qwen/Qwen3-30B-A3B",
        port=8002,
        kv_cache_dtype="fp8",
        enable_prefix_caching=True,
        guided_decoding_backend="xgrammar",
        speculative_method="ngram",
        enable_lora=False,
        gpu_memory_utilization=0.90,
        tensor_parallel_size=2,
        max_model_len=32768,
    )


def build_vllm_serve_args(spec: VLLMServerSpec) -> list[str]:
    """Translate a VLLMServerSpec into exact `vllm serve` CLI arguments."""
    args: list[str] = [
        "vllm",
        "serve",
        spec.model,
        "--host",
        spec.host,
        "--port",
        str(spec.port),
        "--dtype",
        spec.dtype,
        "--kv-cache-dtype",
        "auto" if spec.kv_cache_dtype == "fp16" else spec.kv_cache_dtype,
        "--guided-decoding-backend",
        spec.guided_decoding_backend,
        "--gpu-memory-utilization",
        str(spec.gpu_memory_utilization),
        "--tensor-parallel-size",
        str(spec.tensor_parallel_size),
        "--max-model-len",
        str(spec.max_model_len),
        "--max-num-seqs",
        str(spec.max_num_seqs),
    ]

    if spec.served_model_name:
        args.extend(["--served-model-name", spec.served_model_name])

    if spec.enable_prefix_caching:
        args.append("--enable-prefix-caching")
    else:
        args.append("--no-enable-prefix-caching")

    if spec.speculative_method == "ngram":
        spec_cfg = {
            "method": "ngram",
            "num_speculative_tokens": spec.num_speculative_tokens,
            "prompt_lookup_max": spec.ngram_prompt_lookup_max,
        }
        args.extend(["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))])
    elif spec.speculative_method == "draft" and spec.draft_model:
        spec_cfg = {
            "model": spec.draft_model,
            "num_speculative_tokens": spec.num_speculative_tokens,
        }
        args.extend(["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))])

    if spec.enable_lora:
        args.extend(
            [
                "--enable-lora",
                "--max-loras",
                str(spec.max_loras),
                "--max-lora-rank",
                str(spec.max_lora_rank),
            ]
        )
        if spec.lora_modules:
            args.append("--lora-modules")
            for adapter_name, adapter_path in sorted(spec.lora_modules.items()):
                args.append(f"{adapter_name}={adapter_path}")

    return args


def build_track4_sweep_configs(
    base_model: str = "Qwen/Qwen3-4B",
    lora_modules: dict[str, str] | None = None,
) -> dict[str, VLLMServerSpec]:
    """Generate Experimentation Track 4 (vLLM Serving) sweep matrix for MLflow logging.

    Sweeps:
    - Prefix Caching (on / off)
    - KV-Cache dtype (fp16 / fp8)
    - Speculative Decoding (ngram vs off)
    - Multi-LoRA serving (enabled with 4 domain experts)
    """
    adapters = lora_modules or {
        "mech_interp": "/adapters/mech_interp",
        "graph_ml": "/adapters/graph_ml",
        "causal_ai": "/adapters/causal_ai",
        "bridge_cypher": "/adapters/bridge_cypher",
    }
    return {
        "baseline_no_apc_fp16_no_spec": VLLMServerSpec(
            model=base_model,
            enable_prefix_caching=False,
            kv_cache_dtype="fp16",
            speculative_method="off",
            enable_lora=False,
        ),
        "apc_on_fp16_no_spec": VLLMServerSpec(
            model=base_model,
            enable_prefix_caching=True,
            kv_cache_dtype="fp16",
            speculative_method="off",
            enable_lora=False,
        ),
        "apc_on_fp8_no_spec": VLLMServerSpec(
            model=base_model,
            enable_prefix_caching=True,
            kv_cache_dtype="fp8",
            speculative_method="off",
            enable_lora=False,
        ),
        "apc_on_fp16_ngram_spec": VLLMServerSpec(
            model=base_model,
            enable_prefix_caching=True,
            kv_cache_dtype="fp16",
            speculative_method="ngram",
            enable_lora=False,
        ),
        "apc_on_fp8_ngram_multi_lora": VLLMServerSpec(
            model=base_model,
            enable_prefix_caching=True,
            kv_cache_dtype="fp8",
            speculative_method="ngram",
            enable_lora=True,
            max_loras=len(adapters),
            lora_modules=adapters,
        ),
    }
