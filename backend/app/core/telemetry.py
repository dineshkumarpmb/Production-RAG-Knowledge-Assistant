"""Tracing with OpenTelemetry.

A question produces one trace:

    POST /chat/{conversation_id}/messages          (ObservabilityMiddleware)
      rewrite                                       follow-up -> standalone query (if any)
      retrieve
        search
          keyword | embed_query -> vector           (concurrently)
          fuse, hydrate, rerank
      generate                                      Claude, streamed

Spans are exported over OTLP/HTTP when OTEL_EXPORTER_OTLP_ENDPOINT is set (Jaeger in the
`observability` Compose profile). Without it no provider is installed and spans cost almost
nothing. Log lines carry the current `trace_id`, so a log line leads to its trace.
"""

from collections.abc import MutableMapping
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBasedTraceIdRatio

from app.core.config import Settings

tracer = trace.get_tracer("rag")

_configured = False


def setup_tracing(settings: Settings, service_name: str | None = None) -> bool:
    """Install an exporting tracer provider once per process. False when tracing is off."""
    global _configured
    if _configured or not settings.otel_exporter_otlp_endpoint:
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": service_name or settings.otel_service_name,
                "deployment.environment": settings.env,
            }
        ),
        sampler=ParentBasedTraceIdRatio(settings.otel_sample_ratio),
    )
    endpoint = settings.otel_exporter_otlp_endpoint.rstrip("/") + "/v1/traces"
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    _configured = True
    return True


def add_trace_ids(
    _logger: Any, _method: str, event: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: the current trace and span IDs, when a span is recording."""
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event["trace_id"] = format(context.trace_id, "032x")
        event["span_id"] = format(context.span_id, "016x")
    return event
