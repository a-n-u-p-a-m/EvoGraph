"""Dedicated CPU BGE Embedding Sidecar (Ollama `/api/embeddings` compatible).

Decouples embedding computation from the GPU LLM inference queue so semantic-cache lookups
and retrieval never experience head-of-line blocking behind concurrent LLM generations.
Serves `BAAI/bge-small-en-v1.5` on CPU (pinned to 4 threads to avoid Windows OpenMP E-core
thrashing) with an in-memory LRU cache at `:11435`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from evograph.ingestion.embeddings import DenseTransformerEmbedder

torch.set_num_threads(4)
app = FastAPI(title="EvoGraph Dedicated CPU Embedding Service")
# Force CPU so the embedding worker NEVER contends with vLLM on GPU VRAM/compute!
_embedder = DenseTransformerEmbedder("BAAI/bge-small-en-v1.5", local_files_only=True)
if getattr(_embedder, "_model", None) is not None:
    _embedder._model = _embedder._model.to("cpu")
    _embedder._device = "cpu"


@lru_cache(maxsize=4096)
def _cached_embed(text: str) -> tuple[float, ...]:
    return tuple(_embedder.embed(text))


class EmbedRequest(BaseModel):
    model: str = "bge-small-cpu"
    prompt: str = ""
    input: str | None = None


@app.get("/api/tags")
def api_tags() -> dict[str, Any]:
    return {"models": [{"name": "bge-large-cpu:latest"}]}


@app.post("/api/embeddings")
def api_embeddings(req: EmbedRequest) -> dict[str, Any]:
    text = (req.prompt or req.input or "")[:600]
    return {"embedding": list(_cached_embed(text))}


if __name__ == "__main__":
    port = int(os.getenv("EVOGRAPH_EMBED_SIDECAR_PORT", "11435"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
