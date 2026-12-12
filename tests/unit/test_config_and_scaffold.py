"""Phase 0 baseline tests: typed config loading, env overrides, health payload, and infra YAML."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from evograph.api.main import build_health_payload
from evograph.config import DEFAULT_CONFIG_PATH, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_load_default_config_validates_all_sections() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH, env={})

    assert cfg.app.name == "EvoGraph"
    assert cfg.domains == [
        "mechanistic_interpretability",
        "graph_ml",
        "causal_ai",
    ]
    assert cfg.neo4j.vector_index_name == "evograph_entity_embeddings"
    assert cfg.serving.small_model.name == "Qwen/Qwen3-4B"
    assert cfg.serving.small_model.thinking_mode is False
    assert cfg.serving.large_model.name == "Qwen/Qwen3-30B-A3B"
    assert cfg.serving.large_model.thinking_mode is True
    assert cfg.guardrails.enforce_read_only_hot_path is True
    assert cfg.postgres.dsn == (
        "postgresql://evograph:evograph_dev_password@localhost:5432/evograph_checkpoints"
    )


@pytest.mark.unit
def test_env_overrides_take_precedence_over_yaml() -> None:
    overrides = {
        "EVOGRAPH_ENV": "staging",
        "EVOGRAPH_NEO4J_URI": "bolt://neo4j.internal:7687",
        "EVOGRAPH_POSTGRES_PORT": "5439",
        "EVOGRAPH_VLLM_SMALL_MODEL": "Qwen/Qwen3-4B-Custom",
    }
    cfg = load_config(DEFAULT_CONFIG_PATH, env=overrides)

    assert cfg.app.env == "staging"
    assert cfg.neo4j.uri == "bolt://neo4j.internal:7687"
    assert cfg.postgres.port == 5439
    assert cfg.serving.small_model.name == "Qwen/Qwen3-4B-Custom"


@pytest.mark.unit
def test_health_payload_exposes_expected_metadata() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH, env={})
    payload = build_health_payload(cfg)

    assert payload["status"] == "ok"
    assert payload["service"] == "EvoGraph"
    assert payload["domains"] == [
        "mechanistic_interpretability",
        "graph_ml",
        "causal_ai",
    ]


@pytest.mark.unit
def test_docker_compose_declares_core_infra_services() -> None:
    compose_path = REPO_ROOT / "docker-compose.yml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    services = set(compose["services"].keys())
    expected = {
        "neo4j",
        "redis",
        "postgres",
        "mlflow",
        "langfuse",
        "otel-collector",
        "prometheus",
        "grafana",
        "api",
    }
    assert expected.issubset(services)


@pytest.mark.unit
@pytest.mark.parametrize(
    "relative_path",
    [
        "config/default.yaml",
        "docker-compose.yml",
        "infra/observability/otel-collector-config.yaml",
        "infra/observability/prometheus.yml",
        "infra/observability/grafana/provisioning/datasources/datasources.yml",
        ".github/workflows/ci.yml",
    ],
)
def test_all_yaml_files_parse_cleanly(relative_path: str) -> None:
    target = REPO_ROOT / relative_path
    assert target.exists(), f"Missing expected YAML file: {relative_path}"
    parsed = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
