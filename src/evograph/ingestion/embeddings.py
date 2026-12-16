"""Embedding providers (Dense Transformer, Ollama, CharNgramHash) & Cross-Encoder/RRF rerankers."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two dense float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class EmbeddingProvider(ABC):
    """Strategy interface for dense text embeddings (local deterministic or neural dense model)."""

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class CharNgramHashEmbedder(EmbeddingProvider):
    """Deterministic L2-normalized character 3-gram + word-token hashed embedder."""

    def __init__(self, dim: int = 256) -> None:
        if dim < 16:
            raise ValueError("Embedding dimension must be >= 16.")
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "little")
        idx = raw % self._dim
        sign = 1.0 if (raw >> 63) == 0 else -1.0
        return idx, sign

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        cleaned = " ".join(_TOKEN_RE.findall(text.lower()))
        if not cleaned:
            return vec

        tokens = cleaned.split()
        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += 2.0 * sign
            padded = f"^{tok}$"
            for i in range(max(0, len(padded) - 2)):
                tri = padded[i : i + 3]
                t_idx, t_sign = self._hash_feature(f"c:{tri}")
                vec[t_idx] += 1.0 * t_sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class DenseTransformerEmbedder(EmbeddingProvider):
    """Neural dense embedder using HuggingFace `transformers` (e.g., BAAI/bge-small-en-v1.5).

    Runs on RTX 4050 CUDA (<400 MB VRAM) or CPU, with transparent fallback to CharNgramHashEmbedder
    when offline or when weights are not cached locally.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        fallback_dim: int = 384,
        local_files_only: bool = True,
    ) -> None:
        self._model_name = model_name
        self._dim = fallback_dim
        self._fallback = CharNgramHashEmbedder(dim=fallback_dim)
        self._tokenizer: Any = None
        self._model: Any = None
        self._device = "cpu"
        self._try_load(local_files_only=local_files_only)

    def _try_load(self, *, local_files_only: bool) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name, local_files_only=local_files_only
            )
            self._model = AutoModel.from_pretrained(
                self._model_name, local_files_only=local_files_only
            ).to(self._device)
            self._model.eval()
            hidden = getattr(self._model.config, "hidden_size", None)
            if isinstance(hidden, int) and hidden > 0:
                self._dim = hidden
        except Exception:
            self._tokenizer = None
            self._model = None

    @property
    def is_neural_active(self) -> bool:
        return self._model is not None

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        if self._model is None or self._tokenizer is None:
            return self._fallback.embed(text)
        import torch
        import torch.nn.functional as F  # noqa: N812

        inputs = self._tokenizer(
            text, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)
            # Mean-pool token embeddings masked by attention_mask and L2-normalize
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            normed = F.normalize(pooled, p=2, dim=-1)[0]
            return [float(x) for x in normed.cpu().tolist()]


class OllamaEmbedder(EmbeddingProvider):
    """Calls a local Ollama `/api/embeddings` endpoint (e.g., `nomic-embed-text`)."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dim: int = 768,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dim = dim
        self._fallback = CharNgramHashEmbedder(dim=dim)
        self._client = httpx.Client(
            timeout=10.0,
            trust_env=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self._cache: dict[str, list[float]] = {}
        self._cache_max = 4096

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        try:
            resp = self._client.post(
                f"{self._base_url}/api/embeddings",
                json={"model": self._model, "prompt": text},
            )
            resp.raise_for_status()
            vec = resp.json().get("embedding")
            if isinstance(vec, list) and vec:
                out = [float(x) for x in vec]
                self._dim = len(out)
                if len(self._cache) >= self._cache_max:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[text] = out
                return out
        except Exception:
            pass
        return self._fallback.embed(text)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
) -> dict[str, float]:
    """Combine multiple ranked candidate ID lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank_idx, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank_idx)
    return scores


class CrossEncoderReranker:
    """Second-stage reranker using HuggingFace Cross-Encoder when cached, else phrase+cosine."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        local_files_only: bool = True,
    ) -> None:
        self._model_name = model_name
        self._tokenizer: Any = None
        self._model: Any = None
        self._device = "cpu"
        self._try_load(local_files_only=local_files_only)

    def _try_load(self, *, local_files_only: bool) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name, local_files_only=local_files_only
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self._model_name, local_files_only=local_files_only
            ).to(self._device)
            self._model.eval()
        except Exception:
            self._tokenizer = None
            self._model = None

    @property
    def is_neural_active(self) -> bool:
        return self._model is not None

    def score_pairs(
        self,
        query: str,
        passages: list[str],
        embedder: EmbeddingProvider | None = None,
    ) -> list[float]:
        """Return relevance scores in [0, 1] for each passage relative to `query`."""
        if not passages:
            return []
        if self._model is not None and self._tokenizer is not None:
            import torch

            pairs = [(query, p) for p in passages]
            inputs = self._tokenizer(
                pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self._device)
            with torch.no_grad():
                logits = self._model(**inputs).logits.squeeze(-1)
                probs = torch.sigmoid(logits)
                if probs.ndim == 0:
                    return [float(probs.item())]
                return [float(x) for x in probs.cpu().tolist()]

        # Deterministic phrase + bigram + cosine fallback reranker
        emb = embedder or CharNgramHashEmbedder(dim=256)
        q_vec = emb.embed(query)
        q_tokens = _TOKEN_RE.findall(query.lower())
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))

        scores: list[float] = []
        for passage in passages:
            p_tokens = _TOKEN_RE.findall(passage.lower())
            p_set = set(p_tokens)
            p_bigrams = set(zip(p_tokens, p_tokens[1:], strict=False))

            uni_overlap = len(q_set & p_set) / max(len(q_set), 1)
            bi_overlap = len(q_bigrams & p_bigrams) / max(len(q_bigrams), 1)
            cos = max(0.0, cosine_similarity(q_vec, emb.embed(passage)))
            scores.append(round(0.45 * cos + 0.35 * uni_overlap + 0.20 * bi_overlap, 4))
        return scores
