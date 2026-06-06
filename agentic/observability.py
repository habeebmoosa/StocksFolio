"""
Observability — Langfuse tracing via OpenTelemetry.

Langfuse is **externally hosted** (the user runs their own instance); this
module only *exports* traces to it using OTEL. It is fully optional: when the
LANGFUSE_* credentials are absent, ``setup_observability`` is a clean no-op and
the app runs normally.

Integration path (self-contained, no dependency on Langfuse SDK internals):
  TracerProvider → OTLP/HTTP exporter → {LANGFUSE_HOST}/api/public/otel/v1/traces
  with HTTP Basic auth (public:secret), then Pydantic AI ``Agent.instrument_all()``
  so every agent run + model call is emitted as a GenAI-semconv span.
"""

from __future__ import annotations

import base64
import logging
from contextlib import contextmanager
from typing import Optional

from . import config

log = logging.getLogger("stocksfolio.observability")

_configured = False


def setup_observability(force: bool = False) -> bool:
    """Enable Langfuse tracing if credentials are present. Returns True if on."""
    global _configured
    if _configured and not force:
        return True
    if not config.langfuse_configured():
        log.info("Langfuse not configured (LANGFUSE_PUBLIC_KEY/SECRET_KEY unset) — tracing disabled.")
        return False

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        auth = base64.b64encode(
            f"{config.LANGFUSE_PUBLIC_KEY}:{config.LANGFUSE_SECRET_KEY}".encode()
        ).decode()
        endpoint = config.LANGFUSE_HOST.rstrip("/") + "/api/public/otel/v1/traces"

        provider = TracerProvider(resource=Resource.create({"service.name": "stocksfolio"}))
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(endpoint=endpoint, headers={"Authorization": f"Basic {auth}"})
            )
        )
        trace.set_tracer_provider(provider)

        from pydantic_ai import Agent
        Agent.instrument_all()

        _configured = True
        log.info("Langfuse tracing enabled → %s", endpoint)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("Failed to enable Langfuse tracing (%s); continuing without it.", e)
        return False


@contextmanager
def trace_pipeline(name: str = "stocksfolio.pipeline", **attributes):
    """Wrap a pipeline run in a single parent span.

    Yields a dict; after the block, ``result["trace_id"]`` holds the 32-char
    hex trace id (or None if tracing is disabled) so it can be saved on the Run
    for cross-linking the DB record to the Langfuse trace.
    """
    holder: dict[str, Optional[str]] = {"trace_id": None}
    if not _configured:
        yield holder
        return
    try:
        from opentelemetry import trace
        tracer = trace.get_tracer("stocksfolio")
        with tracer.start_as_current_span(name) as span:
            for k, v in attributes.items():
                try:
                    span.set_attribute(k, v)
                except Exception:  # noqa: BLE001
                    pass
            ctx = span.get_span_context()
            if ctx and ctx.trace_id:
                holder["trace_id"] = format(ctx.trace_id, "032x")
            yield holder
    except Exception as e:  # noqa: BLE001
        log.warning("trace_pipeline span error: %s", e)
        yield holder


def flush() -> None:
    """Force-flush pending spans (call before process exit / after a run)."""
    try:
        from opentelemetry import trace
        provider = trace.get_tracer_provider()
        if hasattr(provider, "force_flush"):
            provider.force_flush()
    except Exception:  # noqa: BLE001
        pass


__all__ = ["setup_observability", "trace_pipeline", "flush"]
