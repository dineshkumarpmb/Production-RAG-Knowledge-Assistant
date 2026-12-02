"""Retrieval spans and stage metrics, the query embedding cache, answer metrics, the usage
report's arithmetic and the simulated generator."""

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import REGISTRY

from app.api.routes.usage import _Row, percentile, summarise
from app.db.access import Principal
from app.embeddings.query_cache import QueryEmbeddingCache, get_query_embedding_cache
from app.generation.service import AnswerOutcome
from app.generation.simulated import SimulatedAnswerGenerator
from app.generation.types import CitationAdded, Completed, TextDelta, Usage
from app.retrieval import service as retrieval_service
from app.retrieval.context import ContextBlock, ContextSegment
from app.retrieval.service import HybridRetriever, RetrievalConfig
from tests.conftest import FakeEmbeddingProvider


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


# --- query embedding cache --------------------------------------------------------------


def test_query_cache_keeps_the_most_recent_queries_per_model() -> None:
    cache = QueryEmbeddingCache(size=2)
    cache.put("m", "a", [1.0])
    cache.put("m", "b", [2.0])
    assert cache.get("m", "a") == [1.0]  # now the most recent
    cache.put("m", "c", [3.0])  # evicts b, the least recently used
    assert cache.get("m", "b") is None
    assert (cache.get("m", "a"), cache.get("m", "c")) == ([1.0], [3.0])
    assert cache.get("other-model", "a") is None
    assert get_query_embedding_cache(0) is None


class _Session:
    info: dict[str, Any]

    def __init__(self) -> None:
        self.info = {}

    def in_transaction(self) -> bool:
        return False


@asynccontextmanager
async def _sessions() -> Any:
    yield _Session()


class CountingEmbedder(FakeEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return super().embed_query(text)


async def test_search_is_traced_stage_by_stage_and_reuses_query_embeddings(
    monkeypatch: pytest.MonkeyPatch, spans: InMemorySpanExporter
) -> None:
    async def no_results(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    monkeypatch.setattr(retrieval_service, "keyword_search", no_results)
    monkeypatch.setattr(retrieval_service, "vector_search", no_results)
    embedder = CountingEmbedder()
    retriever = HybridRetriever(
        _sessions,  # type: ignore[arg-type]
        lambda: embedder,
        RetrievalConfig(),
        query_cache=QueryEmbeddingCache(10),
    )
    principal = Principal(uuid.uuid4(), uuid.uuid4())
    before = sample("rag_retrieval_stage_duration_seconds_count", stage="keyword")

    first = await retriever.search(principal, "hotel limit")
    second = await retriever.search(principal, "hotel limit")

    assert embedder.queries == ["hotel limit"]  # the second search used the cache
    assert "embed_query" in first.timings_ms and "embed_query" not in second.timings_ms
    assert {"keyword", "vector", "fuse", "hydrate", "total"} <= set(second.timings_ms)
    assert sample("rag_retrieval_stage_duration_seconds_count", stage="keyword") == before + 2

    finished = spans.get_finished_spans()
    names = [s.name for s in finished]
    assert names.count("search") == 2 and names.count("embed_query") == 1
    search = next(s for s in finished if s.name == "search")
    children = {s.name for s in finished if s.parent and s.parent.span_id == search.context.span_id}
    assert {"keyword", "embed_query", "vector", "hydrate"} <= children
    assert search.attributes is not None and search.attributes["search.hits"] == 0


# --- answer metrics -----------------------------------------------------------------------


def test_answer_metrics_count_outcome_stages_tokens_and_cost() -> None:
    outcome = AnswerOutcome(
        question="q",
        model="metrics-test-model",
        usage=Usage(input_tokens=1000, output_tokens=200, cache_read_tokens=500, cost_usd=0.01),
        helper_model="metrics-test-helper",
        helper_usage=Usage(input_tokens=90, cost_usd=0.0001),
        retrieval_cost_usd=0.002,
        timings_ms={"retrieval": 120.0, "first_token": 900.0, "total": 2500.0},
    )
    answered = sample("rag_answers_total", outcome="answered")
    rerank_cost = sample("rag_cost_usd_total", component="rerank")
    outcome.record_metrics()

    assert sample("rag_answers_total", outcome="answered") == answered + 1
    assert sample("rag_llm_tokens_total", model="metrics-test-model", kind="output") == 200
    assert sample("rag_llm_tokens_total", model="metrics-test-model", kind="cache_read") == 500
    assert sample("rag_llm_tokens_total", model="metrics-test-helper", kind="input") == 90
    assert sample("rag_cost_usd_total", component="rerank") == pytest.approx(rerank_cost + 0.002)
    assert outcome.total_cost_usd == pytest.approx(0.0121)
    assert AnswerOutcome(question="q", cancelled=True, error="x").result == "cancelled"
    assert AnswerOutcome(question="q", not_found=True).result == "not_found"


# --- usage report ---------------------------------------------------------------------------

TODAY = date(2026, 12, 2)
ALICE, BOB = uuid.UUID(int=1), uuid.UUID(int=2)


def row(day: date, user: uuid.UUID, cost: float, total_ms: float, **kw: Any) -> _Row:
    return _Row(
        created_at=datetime(day.year, day.month, day.day, 12, tzinfo=UTC),
        user_id=user,
        model=kw.get("model", "claude-opus-5-5"),
        cost_usd=cost,
        input_tokens=kw.get("input_tokens", 1000),
        output_tokens=300,
        cache_read_tokens=kw.get("cache_read_tokens", 0),
        cache_write_tokens=0,
        latency_ms={"total": total_ms, "first_token": total_ms / 4},
        not_found=kw.get("not_found", False),
        error=kw.get("error"),
    )


def test_usage_report_groups_by_day_user_and_model_against_the_budget() -> None:
    rows = [
        row(TODAY, ALICE, 0.02, 3000, cache_read_tokens=1000),
        row(TODAY, BOB, 0.03, 5000),
        row(TODAY - timedelta(days=1), ALICE, 0.01, 2000, model="claude-sonnet-5-5"),
        row(TODAY - timedelta(days=1), BOB, 0.0, 60000, error="client_disconnected"),
        row(TODAY - timedelta(days=2), ALICE, 0.0, 400, model=None, not_found=True),
    ]
    report = summarise(
        rows,
        days=3,
        today=TODAY,
        emails={ALICE: "alice@acme.test"},
        budget=0.05,
        budget_action="alert",
    )
    assert [d.date for d in report.daily] == [TODAY - timedelta(days=i) for i in (2, 1, 0)]
    assert [d.questions for d in report.daily] == [1, 2, 2]
    assert report.daily[0].not_found == 1 and report.daily[1].errors == 1
    assert report.today_cost_usd == pytest.approx(0.05) and report.budget_exceeded
    assert report.cost_usd == pytest.approx(0.06) and report.questions == 5
    assert report.cost_per_question_usd == pytest.approx(0.012)
    assert [(u.email, u.questions) for u in report.users] == [("alice@acme.test", 3), (None, 2)]
    assert [m.model for m in report.models] == ["claude-opus-5-5", "claude-sonnet-5-5"]
    total = next(s for s in report.latency if s.stage == "total")
    assert total.samples == 4  # the disconnected answer is left out
    assert (total.p50_ms, total.p95_ms) == (2000.0, 5000.0)
    assert report.cache_read_share == 0.167  # 1000 cached of 6000 input tokens


def test_percentile_is_nearest_rank() -> None:
    assert percentile([], 95) is None
    assert percentile([5.0], 50) == 5.0
    values = [float(v) for v in range(1, 101)]
    assert (percentile(values, 50), percentile(values, 95)) == (50.0, 95.0)


# --- simulated generator -------------------------------------------------------------------


async def test_simulated_generator_streams_a_cited_extract() -> None:
    chunk = uuid.uuid4()
    text = "Hotels are reimbursed up to 150 EUR per night in all cities."
    block = ContextBlock(
        document_id=uuid.uuid4(),
        document_title="Travel Policy",
        filename="travel.pdf",
        page_start=3,
        page_end=3,
        heading_path=["Hotels"],
        chunk_ids=[chunk],
        text=text,
        score=0.9,
        token_count=14,
        segments=[ContextSegment(text, chunk, 3, 3)],
    )
    generator = SimulatedAnswerGenerator(first_token_ms=0, tokens_per_second=1e9)
    events = [e async for e in generator.stream("hotel limit?", [block])]

    streamed = "".join(e.text for e in events if isinstance(e, TextDelta))
    (done,) = [e for e in events if isinstance(e, Completed)]
    (cited,) = [e for e in events if isinstance(e, CitationAdded)]
    assert streamed == done.text == "According to the documents, " + text
    assert cited.citation.page_start == 3 and cited.citation.chunk_ids == [chunk]
    assert done.text[done.spans[0].start : done.spans[0].end] == text
    assert done.usage.cost_usd == 0.0 and done.usage.output_tokens > 0
