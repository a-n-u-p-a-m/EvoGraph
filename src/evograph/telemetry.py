"""Observability spine: structured logging, OpenTelemetry bootstrap, and Langfuse trace hooks."""

from __future__ import annotations

import logging
import os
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
    """Emit a Langfuse trace span when EVOGRAPH_LANGFUSE_ENABLED=true; silent no-op offline."""
    global _LANGFUSE_CLIENT
    if os.getenv("EVOGRAPH_LANGFUSE_ENABLED", "").lower() not in {"1", "true", "yes"}:
        return False
    try:
        if _LANGFUSE_CLIENT is None:
            from langfuse import Langfuse

            _LANGFUSE_CLIENT = Langfuse(
                host=os.getenv("EVOGRAPH_LANGFUSE_HOST", "http://localhost:3001"),
                public_key=os.getenv("EVOGRAPH_LANGFUSE_PUBLIC_KEY", "pk-lf-local-dev"),
                secret_key=os.getenv("EVOGRAPH_LANGFUSE_SECRET_KEY", "sk-lf-local-dev"),
            )
        trace_fn = getattr(_LANGFUSE_CLIENT, "trace", None)
        if callable(trace_fn):
            trace_fn(name=name, input=input_data, output=output_data)
            return True
    except Exception:
        return False
    return False
