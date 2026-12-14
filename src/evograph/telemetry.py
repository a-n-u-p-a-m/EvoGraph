"""Observability spine: structured logging, OpenTelemetry bootstrap, and Langfuse trace hooks."""

from __future__ import annotations

import logging
import os
from datetime import UTC
from typing import Any

from evograph.config import ObservabilityConfig

_LANGFUSE_CLIENT: Any = None


def configure_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure consistent application-wide logging."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("evograph")


def init_telemetry(config: ObservabilityConfig) -> bool:
    """Initialize OpenTelemetry tracing; attach OTLP gRPC exporter only when explicitly enabled."""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
    except ImportError:
        return False

    resource = Resource.create({"service.name": config.service_name})
    provider = TracerProvider(resource=resource)

    if config.enable_otlp_export:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        exporter = OTLPSpanExporter(endpoint=config.otel_endpoint, insecure=True)
        provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    return True


def log_langfuse_trace(
    *,
    name: str,
    input_data: dict[str, Any],
    output_data: dict[str, Any],
) -> bool:
    """Emit a Langfuse trace when EVOGRAPH_LANGFUSE_ENABLED=true; silent no-op offline."""
    global _LANGFUSE_CLIENT
    if os.getenv("EVOGRAPH_LANGFUSE_ENABLED", "").lower() not in {"1", "true", "yes"}:
        return False

    host = (
        os.getenv("EVOGRAPH_LANGFUSE_HOST")
        or os.getenv("LANGFUSE_HOST")
        or "http://localhost:3001"
    ).rstrip("/")
    public_key = (
        os.getenv("EVOGRAPH_LANGFUSE_PUBLIC_KEY")
        or os.getenv("LANGFUSE_PUBLIC_KEY")
        or "pk-lf-evograph-local-dev"
    )
    secret_key = (
        os.getenv("EVOGRAPH_LANGFUSE_SECRET_KEY")
        or os.getenv("LANGFUSE_SECRET_KEY")
        or "sk-lf-evograph-local-dev"
    )
    try:
        if _LANGFUSE_CLIENT is None:
            from langfuse import Langfuse

            _LANGFUSE_CLIENT = Langfuse(
                host=host,
                public_key=public_key,
                secret_key=secret_key,
            )
        trace_fn = getattr(_LANGFUSE_CLIENT, "trace", None)
        if callable(trace_fn):
            trace_fn(name=name, input=input_data, output=output_data)
            return True
    except Exception:
        pass

    # Compatible with both Langfuse v2 server and Langfuse v3+/v5 SDKs via public ingestion API.
    try:
        from datetime import datetime
        from uuid import uuid4

        import httpx

        trace_id = str(uuid4())
        now_iso = datetime.now(UTC).isoformat()
        payload = {
            "batch": [
                {
                    "id": str(uuid4()),
                    "timestamp": now_iso,
                    "type": "trace-create",
                    "body": {
                        "id": trace_id,
                        "timestamp": now_iso,
                        "name": name,
                        "input": input_data,
                        "output": output_data,
                        "metadata": {"service": "evograph-api"},
                    },
                }
            ]
        }
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            resp = client.post(
                f"{host}/api/public/ingestion",
                auth=(public_key, secret_key),
                json=payload,
            )
            return resp.status_code in {200, 201, 207}
    except Exception:
        return False
