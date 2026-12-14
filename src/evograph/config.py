"""Typed configuration loader layering YAML defaults with EVOGRAPH_* environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config" / "default.yaml"


class AppConfig(BaseModel):
    name: str = "EvoGraph"
    env: str = "local"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000


class Neo4jConfig(BaseModel):
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = "evograph_dev_password"
    database: str = "neo4j"
    vector_index_name: str = "evograph_entity_embeddings"
    embedding_dim: int = Field(default=1024, gt=0)


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    semantic_cache_ttl_seconds: int = Field(default=3600, ge=0)
    semantic_cache_threshold: float = Field(default=0.94, ge=0.0, le=1.0)
    ingestion_stream_key: str = "evograph:ingestion:jobs"
    ingestion_consumer_group: str = "evograph-ingestion-workers"


class PostgresConfig(BaseModel):
    host: str = "localhost"
    port: int = 5432
    user: str = "evograph"
    password: str = "evograph_dev_password"
    database: str = "evograph_checkpoints"

    @property
    def dsn(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


class ModelEndpointConfig(BaseModel):
    name: str
    base_url: str
    thinking_mode: bool = False
    max_tokens: int = Field(default=1024, gt=0)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class ServingConfig(BaseModel):
    small_model: ModelEndpointConfig = Field(
        default_factory=lambda: ModelEndpointConfig(
            name="Qwen/Qwen3-4B",
            base_url="http://localhost:8001/v1",
            thinking_mode=False,
        )
    )
    large_model: ModelEndpointConfig = Field(
        default_factory=lambda: ModelEndpointConfig(
            name="Qwen/Qwen3-30B-A3B",
            base_url="http://localhost:8002/v1",
            thinking_mode=True,
            max_tokens=2048,
            temperature=0.2,
        )
    )
    enable_prefix_caching: bool = True
    enable_guided_decoding: bool = True
    speculative_decoding_method: Literal["ngram", "draft", "off"] = "ngram"
    kv_cache_dtype: Literal["fp16", "fp8"] = "fp16"


class IngestionConfig(BaseModel):
    parser_backend: Literal["docling", "mineru"] = "docling"
    entity_resolution_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    hitl_confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    max_retries: int = Field(default=3, ge=0)


class RetrievalConfig(BaseModel):
    default_strategy: Literal["vector_only", "hybrid", "k_hop", "bridge_aware"] = "bridge_aware"
    default_k_hop: int = Field(default=2, ge=1, le=5)
    vector_top_k: int = Field(default=12, ge=1)
    bridge_boost_weight: float = Field(default=1.5, ge=1.0)


class GuardrailsConfig(BaseModel):
    enable_input_rails: bool = True
    enable_cypher_ast_validator: bool = True
    enforce_read_only_hot_path: bool = True
    enable_output_grounding: bool = True
    min_grounding_score: float = Field(default=0.80, ge=0.0, le=1.0)


class ObservabilityConfig(BaseModel):
    service_name: str = "evograph-api"
    otel_endpoint: str = "http://localhost:4317"
    enable_otlp_export: bool = False
    mlflow_tracking_uri: str = "http://localhost:5000"
    langfuse_host: str = "http://localhost:3001"
    prometheus_metrics_path: str = "/metrics"


class EvoGraphConfig(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    domains: list[str] = Field(
        default_factory=lambda: [
            "mechanistic_interpretability",
            "graph_ml",
            "causal_ai",
        ]
    )
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    postgres: PostgresConfig = Field(default_factory=PostgresConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)


def _apply_env_overrides(raw: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    """Overlay EVOGRAPH_* environment variables onto parsed YAML configuration."""
    mapping: list[tuple[str, tuple[str, ...]]] = [
        ("EVOGRAPH_ENV", ("app", "env")),
        ("EVOGRAPH_LOG_LEVEL", ("app", "log_level")),
        ("EVOGRAPH_NEO4J_URI", ("neo4j", "uri")),
        ("EVOGRAPH_NEO4J_USER", ("neo4j", "user")),
        ("EVOGRAPH_NEO4J_PASSWORD", ("neo4j", "password")),
        ("EVOGRAPH_NEO4J_DATABASE", ("neo4j", "database")),
        ("EVOGRAPH_REDIS_URL", ("redis", "url")),
        ("EVOGRAPH_POSTGRES_HOST", ("postgres", "host")),
        ("EVOGRAPH_POSTGRES_PORT", ("postgres", "port")),
        ("EVOGRAPH_POSTGRES_USER", ("postgres", "user")),
        ("EVOGRAPH_POSTGRES_PASSWORD", ("postgres", "password")),
        ("EVOGRAPH_POSTGRES_DB", ("postgres", "database")),
        ("EVOGRAPH_VLLM_SMALL_BASE_URL", ("serving", "small_model", "base_url")),
        ("EVOGRAPH_VLLM_SMALL_MODEL", ("serving", "small_model", "name")),
        ("EVOGRAPH_VLLM_LARGE_BASE_URL", ("serving", "large_model", "base_url")),
        ("EVOGRAPH_VLLM_LARGE_MODEL", ("serving", "large_model", "name")),
        ("EVOGRAPH_OTEL_EXPORTER_OTLP_ENDPOINT", ("observability", "otel_endpoint")),
        ("EVOGRAPH_OTEL_ENABLED", ("observability", "enable_otlp_export")),
        ("EVOGRAPH_MLFLOW_TRACKING_URI", ("observability", "mlflow_tracking_uri")),
        ("EVOGRAPH_LANGFUSE_HOST", ("observability", "langfuse_host")),
    ]

    for env_key, path in mapping:
        value = env.get(env_key)
        if value is None or value == "":
            continue
        cursor = raw
        for segment in path[:-1]:
            cursor = cursor.setdefault(segment, {})
        cursor[path[-1]] = value

    return raw


def load_config(
    config_path: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> EvoGraphConfig:
    """Load and validate EvoGraph configuration from YAML plus environment overrides."""
    effective_env = dict(os.environ) if env is None else env
    if config_path is not None:
        path = Path(config_path)
    else:
        candidates = [
            Path(effective_env["EVOGRAPH_CONFIG_PATH"])
            if effective_env.get("EVOGRAPH_CONFIG_PATH")
            else None,
            DEFAULT_CONFIG_PATH,
            Path.cwd() / "config" / "default.yaml",
            Path("/app/config/default.yaml"),
        ]
        path = next((p for p in candidates if p is not None and p.exists()), DEFAULT_CONFIG_PATH)

    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
    else:
        raw = {}

    merged = _apply_env_overrides(raw, effective_env)
    return EvoGraphConfig.model_validate(merged)
