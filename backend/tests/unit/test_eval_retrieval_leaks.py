"""The retrieval evaluation flags any search that returns a document the asker cannot read,
for every question including unanswerable ones, and the baseline check catches regressions."""

import uuid
from types import SimpleNamespace
from typing import Any

from app.db.access import Principal
from app.evaluation.metrics import GoldRef
from app.evaluation.retrieval import CONFIGS, Question, check_baseline, evaluate
from app.retrieval.service import RetrievalConfig


def hit(filename: str, page: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        filename=filename, page_start=page, page_end=page, heading_path=[], rerank_score=None
    )


class FakeRetriever:
    """Returns the policy page for every query, plus the payroll file for questions about pay."""

    config = RetrievalConfig()

    async def search(self, principal: Principal, query: str, **kw: Any) -> SimpleNamespace:
        hits = [hit("policy.pdf", 2)] + ([hit("payroll.pdf")] if "pay" in query else [])
        return SimpleNamespace(
            hits=hits, reranker_model=None, timings_ms={"total": 5.0}, degraded=[]
        )


PRINCIPAL = Principal(uuid.uuid4(), uuid.uuid4())
QUESTIONS = [
    Question("a", "hotel limit?", (GoldRef("policy.pdf", 2),), "numeric", user="staff"),
    Question("b", "supplemental pay rate?", (), "permission-restricted", user="staff"),
    Question("c", "pay rate for finance?", (GoldRef("payroll.pdf", 1),), "numeric", user="finance"),
]
READABLE = {"staff": {"policy.pdf"}, "finance": {"policy.pdf", "payroll.pdf"}}


async def run(readable: dict[str, set[str]] | None) -> Any:
    return await evaluate(
        QUESTIONS,
        FakeRetriever(),  # type: ignore[arg-type]
        {"staff": PRINCIPAL, "finance": PRINCIPAL},
        default_email="",
        configs=[CONFIGS["keyword"]],
        ks=(1, 5),
        readable=readable,
    )


async def test_leaks_are_counted_including_unanswerable_questions() -> None:
    report = await run(READABLE)
    (summary,) = report.summaries
    # Question b (no gold) is searched too, and leaks payroll.pdf to staff; c is finance's own.
    assert (summary.leaks, summary.leak_checked) == (1, 3)
    assert summary.questions == 2  # ranking metrics still only for answerable questions
    assert {r.id: r.leaks for r in report.results} == {"a": [], "c": []}


async def test_without_access_information_nothing_is_checked() -> None:
    (summary,) = (await run(None)).summaries
    assert (summary.leaks, summary.leak_checked) == (0, 0)


async def test_baseline_flags_drops_and_leaks() -> None:
    report = await run(READABLE)
    baseline = {"summaries": [{"config": "keyword", "metrics": {"recall@1": 1.0, "mrr": 0.5}}]}
    problems = check_baseline(report, baseline, max_drop=0.05)
    assert any("leaking" in p for p in problems)
    # Question c's gold is at rank 2: recall@1 is 0.5 now, a drop from the baseline's 1.0.
    assert "keyword recall@1: 1.000 -> 0.500" in problems
    # MRR is (1 + 1/2) / 2 = 0.75, up from 0.5: improvements are not regressions.
    assert not any("mrr" in p for p in problems)
    assert check_baseline(report, baseline, max_drop=0.6) == ["keyword: 1 leaking searches"]
