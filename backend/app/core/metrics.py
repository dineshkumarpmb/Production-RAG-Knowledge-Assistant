"""Prometheus metrics (served at GET /metrics by app.api.routes.metrics), and the middleware
that traces and counts every HTTP request.

Metric names (Prometheus adds `_total` to counters and `_bucket/_sum/_count` to histograms):

    rag_http_requests{method,route,status}               requests, by route template
    rag_http_request_duration_seconds{method,route}      for chat: the whole streamed answer
    rag_retrieval_stage_duration_seconds{stage}          keyword, embed_query, vector, fuse,
                                                         hydrate, rerank, total
    rag_answer_stage_duration_seconds{stage}             rewrite, retrieval, first_token,
                                                         generation, total
    rag_answers{outcome}                                 answered, not_found, error, cancelled
    rag_llm_tokens{model,kind}                           input, output, cache_read, cache_write
    rag_cost_usd{component}                              answer, helper (rewrite + summaries),
                                                         rerank
    rag_degraded{reason}                                 vector_unavailable, rerank_unavailable,
                                                         rewrite_unavailable
    rag_query_embedding_cache{result}                    hit, miss
    rag_budget_alarms{action}                            an organisation went over its budget
"""

import time

from opentelemetry import propagate
from opentelemetry.trace import SpanKind, Status, StatusCode
from prometheus_client import Counter, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.errors import request_id_var
from app.core.telemetry import tracer

# Seconds. Answers stream for up to a minute or more; retrieval stages are milliseconds.
_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120)

HTTP_REQUESTS = Counter(
    "rag_http_requests", "HTTP requests handled.", ["method", "route", "status"]
)
HTTP_SECONDS = Histogram(
    "rag_http_request_duration_seconds",
    "Time to handle an HTTP request (for streamed answers, until the stream ends).",
    ["method", "route"],
    buckets=_BUCKETS,
)
RETRIEVAL_SECONDS = Histogram(
    "rag_retrieval_stage_duration_seconds",
    "Time spent in each retrieval stage.",
    ["stage"],
    buckets=_BUCKETS,
)
ANSWER_SECONDS = Histogram(
    "rag_answer_stage_duration_seconds",
    "Answer pipeline timings: rewrite, retrieval, first_token, generation, total.",
    ["stage"],
    buckets=_BUCKETS,
)
ANSWERS = Counter("rag_answers", "Questions answered, by outcome.", ["outcome"])
LLM_TOKENS = Counter("rag_llm_tokens", "Claude tokens used.", ["model", "kind"])
COST_USD = Counter("rag_cost_usd", "Model spend in USD.", ["component"])
DEGRADED = Counter("rag_degraded", "Requests served in a degraded mode.", ["reason"])
QUERY_EMBEDDING_CACHE = Counter(
    "rag_query_embedding_cache", "Query embedding cache lookups.", ["result"]
)
BUDGET_ALARMS = Counter(
    "rag_budget_alarms", "An organisation went over its daily budget.", ["action"]
)


class ObservabilityMiddleware:
    """One server span and one request count/duration per HTTP request, labelled by the route
    template (`/documents/{document_id}`), never the raw path, so labels stay few.

    Incoming W3C `traceparent` headers are honoured, so a caller's trace continues here."""

    _SKIP = frozenset({"/metrics", "/healthz", "/readyz"})

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self._SKIP:
            await self.app(scope, receive, send)
            return

        method = scope["method"]
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        status = 500  # unless a response starts: an exception escaped
        started = time.perf_counter()
        with tracer.start_as_current_span(
            f"{method} {scope['path']}",
            context=propagate.extract(headers),
            kind=SpanKind.SERVER,
            attributes={"http.request.method": method},
        ) as span:

            async def send_and_observe(message: Message) -> None:
                nonlocal status
                if message["type"] == "http.response.start":
                    status = message["status"]
                await send(message)

            try:
                await self.app(scope, receive, send_and_observe)
            finally:
                route = getattr(scope.get("route"), "path", None) or "unmatched"
                span.update_name(f"{method} {route}")
                span.set_attribute("http.route", route)
                span.set_attribute("http.response.status_code", status)
                if request_id := request_id_var.get():
                    span.set_attribute("request.id", request_id)
                if status >= 500:
                    span.set_status(Status(StatusCode.ERROR))
                HTTP_REQUESTS.labels(method, route, str(status)).inc()
                HTTP_SECONDS.labels(method, route).observe(time.perf_counter() - started)
