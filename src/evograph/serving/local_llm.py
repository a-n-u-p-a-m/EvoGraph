"""Auto-detection for live OpenAI-compatible serving endpoints (vLLM, Ollama, llama.cpp)."""

from __future__ import annotations

import os

import httpx

from evograph.config import ModelEndpointConfig, ServingConfig
from evograph.serving.client import CascadeRouterClient, HttpxVLLMTransport


def _probe_openai_models(base_url: str, timeout_s: float = 0.5) -> list[str]:
    """Return served model IDs if an OpenAI-compatible `/v1/models` endpoint responds quickly."""
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.get(f"{base_url.rstrip('/')}/models")
            if resp.status_code != 200:
                return []
            data = resp.json().get("data", [])
            return [str(item["id"]) for item in data if isinstance(item, dict) and "id" in item]
    except Exception:
        return []


def auto_detect_cascade_client(serving_cfg: ServingConfig) -> CascadeRouterClient | None:
    """Attach a live CascadeRouterClient if vLLM or Ollama OpenAI API is actively serving.

    Checks (in priority order):
    1. Configured vLLM small endpoint (`serving_cfg.small_model.base_url`, e.g. `:8001/v1`).
    2. Local Ollama OpenAI-compatible endpoint (`EVOGRAPH_OLLAMA_BASE_URL` or `:11434/v1`).
    Returns None cleanly if no local/remote LLM server is running.
    """
    # 1. Check configured vLLM endpoint
    small_models = _probe_openai_models(serving_cfg.small_model.base_url)
    if small_models:
        large_models = _probe_openai_models(serving_cfg.large_model.base_url)
        cfg = serving_cfg.model_copy(deep=True)
        if cfg.small_model.name not in small_models:
            cfg.small_model.name = small_models[0]
        cfg.small_model.max_tokens = min(cfg.small_model.max_tokens, 512)
        if not large_models:
            # Single-server fallback: route both roles to the live vLLM server.
            cfg.large_model = cfg.small_model.model_copy(update={"thinking_mode": False})
        elif cfg.large_model.name not in large_models:
            cfg.large_model.name = large_models[0]
        # Use standard fluent synthesis across both Ollama and vLLM >=0.10 (where legacy
        # `guided_json` extra_body was replaced by `structured_outputs`).
        cfg.enable_guided_decoding = False
        return CascadeRouterClient.from_config(cfg, transport=HttpxVLLMTransport())

    # 2. Check local Ollama OpenAI-compatible endpoint (0-cost local RTX 4050 path!)
    ollama_url = os.getenv("EVOGRAPH_OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    ollama_models = _probe_openai_models(ollama_url)
    chat_models = [m for m in ollama_models if "embed" not in m.lower()]
    if chat_models:
        preferred = next(
            (m for m in chat_models if m.lower().startswith("evograph")),
            next(
                (m for m in chat_models if "qwen" in m.lower() or "llama" in m.lower()),
                chat_models[0],
            ),
        )
        ollama_endpoint = ModelEndpointConfig(
            name=preferred,
            base_url=ollama_url,
            thinking_mode=False,
            max_tokens=1536,
            temperature=0.2,
        )
        cfg = serving_cfg.model_copy(
            update={
                "small_model": ollama_endpoint,
                "large_model": ollama_endpoint.model_copy(update={"max_tokens": 1536}),
                "enable_guided_decoding": False,  # Ollama uses standard JSON/text completion
            }
        )
        return CascadeRouterClient.from_config(cfg, transport=HttpxVLLMTransport())

    return None
