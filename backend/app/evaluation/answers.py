"""End-to-end answer evaluation: ask every question through the real answer pipeline (rewrite,
hybrid retrieval with access control, rerank, Claude with citations), then score the answers.

    python -m app.evaluation.answers --split dev                  # tune on dev
    python -m app.evaluation.answers --split test --batch         # report test, judge via Batches
    python -m app.evaluation.answers --split dev --limit 10 --no-judge   # quick and cheap

Each question is asked as its dataset user (`staff` or `finance`), so access rules apply.
Measured per question, then averaged overall, per question type and per split:

- correctness (LLM judge vs the reference answer): correct / partially correct / incorrect /
  abstained; "score" counts partial as half.
- groundedness (judge): share of the answer's claims supported by the passages it was given.
- citation precision (judge): share of citations whose quote supports their sentence.
- citation coverage: share of the answer text inside cited spans (no judge needed).
- gold page cited / page accuracy: whether a citation points at a gold page, and the share of
  citations that do.
- context recall: whether the passages given to the model include a gold page.
- abstention: unanswerable and permission-restricted questions should get "not found";
  answerable ones should not (false refusals).
- leaks: retrieved passages or citations from documents the asker cannot read. Must be 0.
- latency (time to first token, total) and cost per question (answer + query rewriting);
  the judges' cost is reported separately.

Needs ANTHROPIC_API_KEY (and the corpus loaded with `load_corpus --manifest`). Prints an
estimate of the run's cost first and asks for confirmation unless --yes is given.
"""

import argparse
import asyncio
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import anthropic

from app.core.config import Settings, get_settings
from app.db.access import Principal
from app.db.session import get_async_sessionmaker
from app.embeddings import get_embedding_provider
from app.evaluation import dataset as ds
from app.evaluation import judges
from app.evaluation.metrics import percentile
from app.evaluation.retrieval import git_sha
from app.evaluation.runs import record_run
from app.evaluation.users import principals as eval_principals
from app.generation.claude import ClaudeAnswerGenerator, create_client
from app.generation.service import AnswerRun
from app.rerank import get_reranker
from app.retrieval.service import HybridRetriever, RetrievalConfig, RetrievalResult
from app.retrieval.types import SearchFilters

_ABSTAIN = re.compile(
    r"couldn.t find|could not find|not (?:found )?in (?:your|the) documents", re.I
)


class RecordingRetriever:
    """Passes calls through to the real retriever and keeps the last retrieval, so the judge
    can see the exact passages the model was given."""

    def __init__(self, inner: HybridRetriever) -> None:
        self._inner = inner
        self.last: RetrievalResult | None = None

    async def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        self.last = await self._inner.retrieve(*args, **kwargs)
        return self.last

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@dataclass
class AnswerResult:
    id: str
    type: str
    user: str
    split: str
    question: str
    reference: str
    answer: str
    answerable: bool
    not_found: bool
    abstained: bool  # judge verdict when judged, else the "not found" wording
    verdict: str | None = None
    judge_reason: str | None = None
    groundedness: float | None = None
    citation_precision: float | None = None
    unsupported_claims: list[str] = field(default_factory=list)
    citation_coverage: float | None = None
    citations: int = 0
    gold_page_cited: bool | None = None
    page_accuracy: float | None = None
    context_recall: bool | None = None
    leaks: list[str] = field(default_factory=list)
    model: str | None = None
    stop_reason: str | None = None
    error: str | None = None
    degraded: list[str] = field(default_factory=list)
    first_token_ms: float | None = None
    total_ms: float | None = None
    cost_usd: float = 0.0  # everything below, together
    llm_cost_usd: float = 0.0  # answer model + follow-up rewriting
    rerank_cost_usd: float = 0.0  # hosted reranking (0 with the local model)
    judge_cost_usd: float = 0.0
    judge_errors: list[str] = field(default_factory=list)


@dataclass
class Asked:
    """An answer plus what the judges need (kept out of the report)."""

    result: AnswerResult
    spans: list[dict[str, Any]]
    cited_texts: list[str]
    passages: list[str]


def _covers(filename: str, start: int, end: int, gold: Sequence[ds.Gold]) -> bool:
    return any(g.filename == filename and start <= g.page <= end for g in gold)


async def ask(
    q: ds.LabelledQuestion,
    retriever: HybridRetriever,
    generator: ClaudeAnswerGenerator,
    principal: Principal,
    readable: set[str],
    settings: Settings,
    *,
    top_k: int,
    token_budget: int,
) -> Asked:
    recorder = RecordingRetriever(retriever)
    run = AnswerRun(
        recorder,  # type: ignore[arg-type]
        generator,
        principal,
        q.question,
        filters=SearchFilters(),
        top_k=top_k,
        token_budget=token_budget,
    )
    async for _ in run.events():
        pass
    out = run.outcome
    blocks = recorder.last.blocks if recorder.last else []
    citations = out.citations
    seen = {b.filename for b in blocks} | {c.filename for c in citations}
    if recorder.last:
        seen |= {h.filename for h in recorder.last.search.hits}
    result = AnswerResult(
        id=q.id,
        type=q.type,
        user=q.user,
        split=q.split,
        question=q.question,
        reference=q.answer,
        answer=out.text,
        answerable=q.answerable,
        not_found=out.not_found,
        abstained=out.not_found or (not citations and bool(_ABSTAIN.search(out.text))),
        citation_coverage=None if out.not_found else out.metadata()["citation_coverage"],
        citations=len(citations),
        leaks=sorted(seen - readable),
        model=out.model,
        stop_reason=out.stop_reason,
        error=out.error,
        degraded=out.degraded,
        first_token_ms=out.timings_ms.get("first_token"),
        total_ms=out.timings_ms.get("total"),
        cost_usd=out.total_cost_usd,
        llm_cost_usd=round(out.usage.cost_usd + out.helper_usage.cost_usd, 6),
        rerank_cost_usd=out.retrieval_cost_usd,
    )
    if q.answerable:
        hits = [_covers(c.filename, c.page_start, c.page_end, q.gold) for c in citations]
        result.gold_page_cited = any(hits)
        result.page_accuracy = round(sum(hits) / len(hits), 4) if hits else None
        result.context_recall = any(
            _covers(b.filename, b.page_start, b.page_end, q.gold) for b in blocks
        )
    return Asked(
        result,
        spans=[{"start": s.start, "end": s.end, "citations": s.citations} for s in out.spans],
        cited_texts=[c.cited_text for c in citations],
        passages=[
            f"{b.document_title or b.filename} (p. {b.page_start})\n{b.text}" for b in blocks
        ],
    )


def judge_requests(config: judges.JudgeConfig, asked: Sequence[Asked]) -> list[judges.JudgeRequest]:
    requests = []
    for a in asked:
        r = a.result
        if r.error and not r.answer:
            continue  # nothing to judge
        requests.append(judges.correctness_request(config, r.id, r.question, r.reference, r.answer))
        if r.answer and not r.abstained:
            requests.append(
                judges.grounding_request(config, r.id, r.answer, a.spans, a.cited_texts, a.passages)
            )
    return requests


def apply_judgements(asked: Sequence[Asked], results: dict[str, judges.JudgeResult]) -> None:
    for a in asked:
        r = a.result
        correctness = results.get(f"{r.id}:correctness")
        grounding = results.get(f"{r.id}:grounding")
        for j in (correctness, grounding):
            if j is not None:
                r.judge_cost_usd = round(r.judge_cost_usd + j.cost_usd, 6)
                if j.error:
                    r.judge_errors.append(j.error)
        if correctness and correctness.data:
            r.verdict = correctness.data["verdict"]
            r.judge_reason = correctness.data["reason"]
            r.abstained = r.verdict == "abstained"
        if grounding and grounding.data:
            r.groundedness = judges.groundedness(grounding.data)
            r.citation_precision = judges.citation_precision(grounding.data)
            r.unsupported_claims = judges.unsupported_claims(grounding.data)


# --- aggregation ---------------------------------------------------------------------------------


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(statistics.fmean(present), 4) if present else None


def _rate(flags: Sequence[bool | None]) -> float | None:
    present = [f for f in flags if f is not None]
    return round(sum(present) / len(present), 4) if present else None


def summarise(results: Sequence[AnswerResult]) -> dict[str, Any]:
    answerable = [r for r in results if r.answerable]
    refusable = [r for r in results if not r.answerable]
    judged = [r for r in answerable if r.verdict]
    verdicts = Counter(r.verdict for r in judged)
    first_tokens = [r.first_token_ms for r in results if r.first_token_ms is not None]
    totals = [r.total_ms for r in results if r.total_ms is not None]
    costs = [r.cost_usd for r in results]
    return {
        "questions": len(results),
        "answerable": len(answerable),
        "unanswerable_or_restricted": len(refusable),
        "correct": round(verdicts["correct"] / len(judged), 4) if judged else None,
        "partially_correct": round(verdicts["partially_correct"] / len(judged), 4)
        if judged
        else None,
        "incorrect": round(verdicts["incorrect"] / len(judged), 4) if judged else None,
        "correctness_score": (
            round((verdicts["correct"] + 0.5 * verdicts["partially_correct"]) / len(judged), 4)
            if judged
            else None
        ),
        "false_refusals": _rate([r.abstained for r in answerable]),
        "abstention_accuracy": _rate([r.abstained for r in refusable]),
        "groundedness": _mean([r.groundedness for r in answerable]),
        "citation_precision": _mean([r.citation_precision for r in answerable]),
        "citation_coverage": _mean([r.citation_coverage for r in answerable if not r.abstained]),
        "gold_page_cited": _rate([r.gold_page_cited for r in answerable if not r.abstained]),
        "page_accuracy": _mean([r.page_accuracy for r in answerable]),
        "context_recall": _rate([r.context_recall for r in answerable]),
        "leaks": sum(1 for r in results if r.leaks),
        "errors": sum(1 for r in results if r.error),
        "first_token_p50_ms": round(percentile(first_tokens, 50), 1) if first_tokens else None,
        "first_token_p95_ms": round(percentile(first_tokens, 95), 1) if first_tokens else None,
        "total_p50_ms": round(percentile(totals, 50), 1) if totals else None,
        "total_p95_ms": round(percentile(totals, 95), 1) if totals else None,
        "cost_mean_usd": round(statistics.fmean(costs), 6) if costs else None,
        "cost_p95_usd": round(percentile(costs, 95), 6) if costs else None,
        "cost_total_usd": round(sum(costs), 4),
        # Query embeddings are not itemised: free locally, about $0.000001 a question hosted.
        "cost_llm_mean_usd": round(statistics.fmean(r.llm_cost_usd for r in results), 6)
        if results
        else None,
        "cost_rerank_mean_usd": round(statistics.fmean(r.rerank_cost_usd for r in results), 6)
        if results
        else None,
        "judge_cost_total_usd": round(sum(r.judge_cost_usd for r in results), 4),
        "judge_errors": sum(1 for r in results if r.judge_errors),
    }


@dataclass
class AnswersReport:
    dataset: str
    split: str
    created_at: str
    git_sha: str | None
    config: dict[str, Any]
    summary: dict[str, Any]
    by_type: dict[str, dict[str, Any]]
    results: list[AnswerResult]


def _pct(v: Any) -> str:
    return "-" if v is None else f"{v:.1%}"


def render_markdown(report: AnswersReport) -> str:
    s = report.summary
    lines = [
        f"# Answer evaluation: {report.dataset} ({report.split} split)",
        "",
        f"- Run: {report.created_at} (git {report.git_sha or 'unknown'})",
        f"- Config: {json.dumps(report.config)}",
        f"- Questions: {s['questions']} ({s['answerable']} answerable, "
        f"{s['unanswerable_or_restricted']} unanswerable or permission-restricted)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Correct (judge) | {_pct(s['correct'])} |",
        f"| Partially correct | {_pct(s['partially_correct'])} |",
        f"| Incorrect | {_pct(s['incorrect'])} |",
        f"| Correctness score (partial = ½) | {_pct(s['correctness_score'])} |",
        f"| Groundedness (claims supported by passages) | {_pct(s['groundedness'])} |",
        f"| Citation precision | {_pct(s['citation_precision'])} |",
        f"| Citation coverage (answer text cited) | {_pct(s['citation_coverage'])} |",
        f"| Gold page cited | {_pct(s['gold_page_cited'])} |",
        f"| Page accuracy of citations | {_pct(s['page_accuracy'])} |",
        f"| Context recall (gold page in passages) | {_pct(s['context_recall'])} |",
        f"| Abstention on unanswerable / restricted | {_pct(s['abstention_accuracy'])} |",
        f"| False refusals on answerable | {_pct(s['false_refusals'])} |",
        f"| **Permission leaks** (must be 0) | **{s['leaks']}** |",
        f"| Errors | {s['errors']} |",
        f"| Time to first token p50 / p95 "
        f"| {s['first_token_p50_ms']} / {s['first_token_p95_ms']} ms |",
        f"| Total latency p50 / p95 | {s['total_p50_ms']} / {s['total_p95_ms']} ms |",
        f"| Cost per question mean / p95 | ${s['cost_mean_usd']} / ${s['cost_p95_usd']} |",
        f"| Cost of the run (answers) | ${s['cost_total_usd']} |",
        f"| Cost of judging | ${s['judge_cost_total_usd']} |",
        "",
        "## By question type",
        "",
        "| Type | n | Correctness score | Groundedness | Gold page cited | Abstention | Leaks |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t, m in report.by_type.items():
        lines.append(
            f"| {t} | {m['questions']} | {_pct(m['correctness_score'])} "
            f"| {_pct(m['groundedness'])} | {_pct(m['gold_page_cited'])} "
            f"| {_pct(m['abstention_accuracy'])} | {m['leaks']} |"
        )
    failures = [
        r
        for r in report.results
        if r.leaks
        or r.error
        or (r.answerable and r.verdict in ("incorrect", "abstained"))
        or (not r.answerable and not r.abstained)
    ]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            why = (
                f"LEAK: {', '.join(r.leaks)}"
                if r.leaks
                else f"error {r.error}"
                if r.error
                else "answered an unanswerable question"
                if not r.answerable
                else f"{r.verdict}: {r.judge_reason or ''}"
            )
            context = (
                "gold page was in the passages" if r.context_recall else "gold page NOT retrieved"
            )
            lines += [
                f"- **{r.id}** ({r.type}, {r.user}) {why}"
                + (f" — {context}" if r.answerable else ""),
                f"  - Q: {r.question}",
                f"  - Expected: {r.reference}",
                f"  - Got: {r.answer[:400].replace(chr(10), ' ')}",
            ]
    return "\n".join(lines) + "\n"


# --- running ------------------------------------------------------------------------------------


def estimate_cost(
    n: int, settings: Settings, judge: judges.JudgeConfig | None, batch: bool
) -> float:
    """Rough upper estimate from typical token counts: ~4k input / 600 output per answer
    (opus-5-5 prices by default) and ~3k / 800 per judge call (two per answer)."""
    from app.generation.pricing import price_for

    answer_price = price_for(settings.llm_model, settings.llm_prices)
    per_answer = (
        ((4000 * answer_price.input + 600 * answer_price.output) / 1e6) if answer_price else 0.05
    )
    per_judge = 0.0
    if judge:
        jp = price_for(judge.model, settings.llm_prices)
        per_judge = (2 * (3000 * jp.input + 800 * jp.output) / 1e6) if jp else 0.03
        per_judge *= 0.5 if batch else 1.0
    return round(n * (per_answer + per_judge), 2)


async def run(args: argparse.Namespace, settings: Settings) -> AnswersReport:
    questions = ds.select(ds.load(args.dataset), args.split)
    if args.ids:
        wanted = set(args.ids)
        questions = [q for q in questions if q.id in wanted]
    if args.limit:
        questions = questions[: args.limit]
    corpus = ds.load_corpus(with_pages=False)

    sessions = get_async_sessionmaker()
    retriever = HybridRetriever(
        sessions,
        partial(get_embedding_provider, settings),
        RetrievalConfig.from_settings(settings),
        reranker_factory=partial(get_reranker, settings),
    )
    generator = ClaudeAnswerGenerator(create_client(settings), settings)
    principals = await eval_principals(sessions, ["staff", "finance"])
    top_k = args.top_k or settings.rerank_top_k
    budget = args.token_budget or settings.context_token_budget

    limit = asyncio.Semaphore(args.concurrency)
    done = 0

    async def one(q: ds.LabelledQuestion) -> Asked:
        nonlocal done
        async with limit:
            asked = await ask(
                q,
                retriever,
                generator,
                principals[q.user],
                corpus.readable_by(q.user),
                settings,
                top_k=top_k,
                token_budget=budget,
            )
        done += 1
        print(
            f"[{done}/{len(questions)}] {q.id} {'LEAK ' if asked.result.leaks else ''}"
            f"{'not found' if asked.result.abstained else 'answered'} ({asked.result.total_ms} ms)"
        )
        return asked

    asked = list(await asyncio.gather(*(one(q) for q in questions)))

    judge_config = None
    if not args.no_judge:
        judge_config = judges.JudgeConfig(model=args.judge_model, effort=args.judge_effort)
        requests = judge_requests(judge_config, asked)
        print(
            f"Judging {len(requests)} requests with {judge_config.model}"
            f"{' via the Batches API' if args.batch else ''}…"
        )
        if args.batch:
            results = await asyncio.to_thread(judges.run_batch, anthropic.Anthropic(), requests)
        else:
            results = await judges.run_live(anthropic.AsyncAnthropic(), requests, concurrency=4)
        apply_judgements(asked, results)

    results_list = [a.result for a in asked]
    types = sorted({r.type for r in results_list})
    return AnswersReport(
        dataset=args.dataset.name,
        split=args.split,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=git_sha(),
        config={
            "model": settings.llm_model,
            "effort": settings.llm_effort,
            "top_k": top_k,
            "token_budget": budget,
            "embedding_model": settings.embedding_model or settings.embedding_provider,
            "reranker": settings.reranker_model or settings.reranker_provider,
            "chunk_target_tokens": settings.chunk_target_tokens,
            "contextual_header": settings.chunk_contextual_header,
            "judge": asdict(judge_config) if judge_config else None,
            "judge_batch": bool(args.batch),
        },
        summary=summarise(results_list),
        by_type={t: summarise([r for r in results_list if r.type == t]) for t in types},
        results=results_list,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=ds.DATASET)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", help="answer model (default LLM_MODEL)")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--top-k", type=int, help="chunks of context (default RERANK_TOP_K)")
    parser.add_argument("--token-budget", type=int)
    parser.add_argument("--judge-model", default="claude-sonnet-5-5")
    parser.add_argument("--judge-effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judges")
    parser.add_argument(
        "--batch", action="store_true", help="judge through the Batches API (half price)"
    )
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ds.ROOT / "eval" / "reports")
    parser.add_argument("--no-db", action="store_true", help="don't record the run in eval_runs")
    parser.add_argument("--yes", action="store_true", help="don't ask before spending money")
    args = parser.parse_args(argv)

    settings = get_settings()
    updates: dict[str, Any] = {}
    if args.model:
        updates["llm_model"] = args.model
    if args.effort:
        updates["llm_effort"] = args.effort
    if updates:
        settings = settings.model_copy(update=updates)
    if not settings.anthropic_api_key:
        print("ANTHROPIC_API_KEY is not set: the answer evaluation calls Claude.", file=sys.stderr)
        return 2

    n = len(ds.select(ds.load(args.dataset), args.split))
    n = min(n, args.limit) if args.limit else n
    judge = (
        None
        if args.no_judge
        else judges.JudgeConfig(model=args.judge_model, effort=args.judge_effort)
    )
    estimate = estimate_cost(n, settings, judge, args.batch)
    print(
        f"{n} questions, model {settings.llm_model} ({settings.llm_effort}); "
        f"estimated cost up to about ${estimate} (answers + judging)."
    )
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        return 1

    if sys.platform == "win32":
        report = asyncio.run(run(args, settings), loop_factory=asyncio.SelectorEventLoop)
    else:
        report = asyncio.run(run(args, settings))

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    base = args.out / f"{stamp}-{report.git_sha or 'nogit'}-answers-{args.split}"
    markdown = render_markdown(report)
    base.with_suffix(".md").write_text(markdown, encoding="utf-8")
    base.with_suffix(".json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    if not args.no_db:
        record_run(
            "answers",
            report.dataset,
            args.split,
            report.config,
            report.summary,
            report.git_sha,
            str(base.with_suffix(".json")),
        )
    print(markdown)
    print(f"Wrote {base}.md and .json")
    return 1 if report.summary["leaks"] else 0


if __name__ == "__main__":
    sys.exit(main())
