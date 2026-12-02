"""Retrieval-only evaluation: Recall@k, MRR, nDCG@10 and latency per search configuration
(keyword, vector, hybrid, hybrid+rerank).

Runs against the configured database and embedding provider (the same ones the API uses):

    python -m app.evaluation.retrieval --split dev        # labelled dataset (qa.jsonl)
    python -m app.evaluation.retrieval --dataset ../eval/datasets/sample_qa.jsonl \
        --user-email you@example.com                      # sample dataset

Dataset: one JSON object per line,
    {"id": "q1", "question": "...", "type": "exact-term",
     "gold": [{"filename": "security.md", "page": 1, "heading": "Incident codes"}],
     "user_email": "optional; defaults to --user-email"}
Questions with an empty "gold" list are unanswerable. They are left out of the ranking metrics;
with reranking, their best scores feed a table showing how a RERANK_MIN_SCORE threshold would
trade correct refusals against wrongly refused answerable questions.
"""

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.db.access import Principal
from app.db.models import User, UserGroup
from app.db.session import get_async_sessionmaker
from app.embeddings import get_embedding_provider
from app.evaluation.dataset import DATASET, ROOT, load_corpus, split_of
from app.evaluation.metrics import (
    GoldRef,
    RetrievedChunk,
    gains,
    hit_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from app.evaluation.runs import record_run
from app.evaluation.users import EVAL_USERS
from app.rerank import get_reranker
from app.retrieval.service import HybridRetriever, RetrievalConfig
from app.retrieval.types import Mode

DEFAULT_KS = (1, 5, 10, 20)
THRESHOLDS = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5)


@dataclass(frozen=True)
class EvalConfig:
    label: str
    mode: Mode
    rerank: bool = False


CONFIGS = {
    c.label: c
    for c in (
        EvalConfig("keyword", Mode.KEYWORD),
        EvalConfig("vector", Mode.VECTOR),
        EvalConfig("hybrid", Mode.HYBRID),
        EvalConfig("hybrid+rerank", Mode.HYBRID, rerank=True),
    )
}


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    gold: tuple[GoldRef, ...]
    type: str = "unspecified"
    user_email: str | None = None  # sample dataset: an account email
    user: str | None = None  # labelled dataset: "staff" | "finance" (app.evaluation.users)
    split: str = "dev"

    @property
    def asker(self) -> str | None:
        return self.user or self.user_email


@dataclass
class QuestionResult:
    id: str
    type: str
    config: str
    first_relevant_rank: int | None
    metrics: dict[str, float]
    latency_ms: float
    degraded: list[str]
    rerank_ms: float | None = None
    best_rerank_score: float | None = None
    leaks: list[str] = field(default_factory=list)  # documents returned that the asker can't read


@dataclass
class ConfigSummary:
    config: str
    questions: int
    metrics: dict[str, float]
    by_type: dict[str, dict[str, float]]
    latency_p50_ms: float
    latency_p95_ms: float
    degraded_queries: int
    rerank_p50_ms: float | None = None
    rerank_p95_ms: float | None = None
    leaks: int = 0  # searches that returned a document the asker cannot read (must be 0)
    leak_checked: int = 0  # searches checked for leaks (includes unanswerable questions)


@dataclass
class Report:
    dataset: str
    created_at: str
    git_sha: str | None
    config: dict[str, Any]
    answerable: int
    unanswerable: int
    summaries: list[ConfigSummary]
    results: list[QuestionResult] = field(default_factory=list)
    # Per candidate RERANK_MIN_SCORE: share of unanswerable questions correctly refused and
    # of answerable questions wrongly refused (best reranked score below the threshold).
    thresholds: list[dict[str, float]] = field(default_factory=list)


def load_dataset(path: Path) -> list[Question]:
    questions = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            questions.append(
                Question(
                    id=str(raw["id"]),
                    question=raw["question"],
                    gold=tuple(
                        GoldRef(g["filename"], int(g["page"]), g.get("heading"))
                        for g in raw.get("gold", [])
                    ),
                    type=raw.get("type", "unspecified"),
                    user_email=raw.get("user_email"),
                    user=raw.get("user"),
                    split=split_of(str(raw["id"])),
                )
            )
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}:{line_no}: invalid question: {exc}") from exc
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    return questions


def score(
    ranking: Sequence[RetrievedChunk], gold: Sequence[GoldRef], ks: Sequence[int]
) -> dict[str, float]:
    metrics = {f"recall@{k}": recall_at_k(ranking, gold, k) for k in ks}
    metrics |= {f"hit@{k}": hit_at_k(ranking, gold, k) for k in ks}
    metrics["mrr"] = reciprocal_rank(ranking, gold)
    metrics["ndcg@10"] = ndcg_at_k(ranking, gold, 10)
    return metrics


def _mean(rows: list[dict[str, float]]) -> dict[str, float]:
    return (
        {key: round(statistics.fmean(r[key] for r in rows), 4) for key in rows[0]} if rows else {}
    )


async def _principals(sessions: Any, askers: set[str]) -> dict[str, Principal]:
    """Principals, with their groups, for evaluation user names ("staff") or emails."""
    emails = {a: EVAL_USERS.get(a, a) for a in askers}
    async with sessions() as session:
        users = {
            u.email: u
            for u in await session.scalars(select(User).where(User.email.in_(emails.values())))
        }
        if missing := set(emails.values()) - set(users):
            raise ValueError(f"Unknown users in dataset: {', '.join(sorted(missing))}")
        groups: dict[Any, list[Any]] = {}
        for user_id, group_id in await session.execute(
            select(UserGroup.user_id, UserGroup.group_id).where(
                UserGroup.user_id.in_([u.id for u in users.values()])
            )
        ):
            groups.setdefault(user_id, []).append(group_id)
    return {
        a: Principal.of(users[e], tuple(groups.get(users[e].id, []))) for a, e in emails.items()
    }


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


async def evaluate(
    questions: Sequence[Question],
    retriever: HybridRetriever,
    principals: dict[str, Principal],
    *,
    default_email: str,
    configs: Sequence[EvalConfig],
    ks: Sequence[int] = DEFAULT_KS,
    dataset_name: str = "",
    readable: dict[str, set[str]] | None = None,
) -> Report:
    """`readable`: asker -> filenames they may read. When given, every search (unanswerable
    and permission-restricted questions included) is checked for documents outside it."""
    answerable = [q for q in questions if q.gold]
    results: list[QuestionResult] = []
    summaries: list[ConfigSummary] = []
    thresholds: list[dict[str, float]] = []
    for config in configs:
        rows: list[QuestionResult] = []
        refusal_scores: list[float] = []  # best reranked score per unanswerable question
        leaks = checked = 0
        for q in questions:
            asker = q.asker or default_email
            if not q.gold and not config.rerank and readable is None:
                continue
            result = await retriever.search(
                principals[asker],
                q.question,
                mode=config.mode,
                top_k=max(ks),
                collapse_duplicates=False,  # a duplicate may be the gold chunk's twin
                rerank=config.rerank,
            )
            best = result.hits[0].rerank_score if result.reranker_model and result.hits else None
            leaked: list[str] = []
            if readable is not None:
                checked += 1
                leaked = sorted({h.filename for h in result.hits} - readable[asker])
                if leaked:
                    leaks += 1
                    print(f"LEAK {q.id} ({config.label}): {asker} got {leaked}", file=sys.stderr)
            if not q.gold:
                refusal_scores.append(best or 0.0)
                continue
            ranking = [
                RetrievedChunk(h.filename, h.page_start, h.page_end, tuple(h.heading_path))
                for h in result.hits
            ]
            first = next((i for i, g in enumerate(gains(ranking, q.gold), 1) if g), None)
            rows.append(
                QuestionResult(
                    id=q.id,
                    type=q.type,
                    config=config.label,
                    first_relevant_rank=first,
                    metrics=score(ranking, q.gold, ks),
                    latency_ms=result.timings_ms.get("total", 0.0),
                    degraded=result.degraded,
                    rerank_ms=result.timings_ms.get("rerank"),
                    best_rerank_score=best,
                    leaks=leaked,
                )
            )
        summary = _summarise(config, rows)
        summary.leaks, summary.leak_checked = leaks, checked
        summaries.append(summary)
        results.extend(rows)
        answer_scores = [r.best_rerank_score for r in rows if r.best_rerank_score is not None]
        if config.rerank and not thresholds and answer_scores and refusal_scores:
            thresholds = [
                {
                    "threshold": t,
                    "unanswerable_refused": round(
                        sum(s < t for s in refusal_scores) / len(refusal_scores), 3
                    ),
                    "answerable_refused": round(
                        sum(s < t for s in answer_scores) / len(answer_scores), 3
                    ),
                }
                for t in THRESHOLDS
            ]

    return Report(
        dataset=dataset_name,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=git_sha(),
        config=asdict(retriever.config) | {"ks": list(ks)},
        answerable=len(answerable),
        unanswerable=len(questions) - len(answerable),
        summaries=summaries,
        results=results,
        thresholds=thresholds,
    )


def _summarise(config: EvalConfig, rows: list[QuestionResult]) -> ConfigSummary:
    latencies = [r.latency_ms for r in rows]
    rerank = [r.rerank_ms for r in rows if r.rerank_ms is not None]
    types = sorted({r.type for r in rows})
    return ConfigSummary(
        config=config.label,
        questions=len(rows),
        metrics=_mean([r.metrics for r in rows]),
        by_type={t: _mean([r.metrics for r in rows if r.type == t]) for t in types},
        latency_p50_ms=round(percentile(latencies, 50), 1),
        latency_p95_ms=round(percentile(latencies, 95), 1),
        degraded_queries=sum(1 for r in rows if r.degraded),
        rerank_p50_ms=round(percentile(rerank, 50), 1) if rerank else None,
        rerank_p95_ms=round(percentile(rerank, 95), 1) if rerank else None,
    )


def render_markdown(report: Report, ks: Sequence[int]) -> str:
    cols = [f"recall@{k}" for k in ks] + ["mrr", "ndcg@10"]
    lines = [
        f"# Retrieval evaluation: {report.dataset}",
        "",
        f"- Run: {report.created_at} (git {report.git_sha or 'unknown'})",
        f"- Questions: {report.answerable} answerable, {report.unanswerable} unanswerable",
        f"- Config: {json.dumps(report.config)}",
        "",
        "| Config | "
        + " | ".join(cols)
        + " | p50 ms | p95 ms | Rerank p50 ms | Degraded | Leaks |",
        "|------|" + "|".join("---:" for _ in cols) + "|---:|---:|---:|---:|---:|",
    ]
    for s in report.summaries:
        values = " | ".join(f"{s.metrics.get(c, 0):.3f}" for c in cols)
        latency = f"{s.latency_p50_ms} | {s.latency_p95_ms} | {s.rerank_p50_ms or '-'}"
        leaks = f"{s.leaks} / {s.leak_checked}" if s.leak_checked else "-"
        lines.append(f"| {s.config} | {values} | {latency} | {s.degraded_queries} | {leaks} |")
    lines += ["", "## Recall@5 by question type", ""]
    types = sorted({t for s in report.summaries for t in s.by_type})
    lines.append("| Type | " + " | ".join(s.config for s in report.summaries) + " |")
    lines.append("|------|" + "|".join("---:" for _ in report.summaries) + "|")
    for t in types:
        row = " | ".join(f"{s.by_type.get(t, {}).get('recall@5', 0):.3f}" for s in report.summaries)
        lines.append(f"| {t} | {row} |")
    if report.thresholds:
        lines += [
            "",
            "## Rerank score threshold (RERANK_MIN_SCORE)",
            "",
            "| Threshold | Unanswerable correctly refused | Answerable wrongly refused |",
            "|---:|---:|---:|",
        ]
        lines += [
            f"| {t['threshold']} | {t['unanswerable_refused']:.0%} "
            f"| {t['answerable_refused']:.0%} |"
            for t in report.thresholds
        ]
    misses = [r for r in report.results if r.first_relevant_rank is None]
    if misses:
        lines += ["", "## Questions with no relevant chunk in the top results", ""]
        lines += [f"- `{r.id}` ({r.type}, {r.config})" for r in misses]
    return "\n".join(lines) + "\n"


async def _main(args: argparse.Namespace, settings: Settings) -> Report:
    questions = [
        q for q in load_dataset(args.dataset) if args.split == "all" or q.split == args.split
    ]
    if args.ids_file:
        wanted = set(args.ids_file.read_text(encoding="utf-8").split())
        questions = [q for q in questions if q.id in wanted]
    if not questions:
        raise SystemExit("No questions selected.")
    sessions = get_async_sessionmaker()
    config = replace(
        RetrievalConfig.from_settings(settings),
        **{k: v for k, v in vars(args).items() if k in _TUNABLE and v is not None},
    )
    retriever = HybridRetriever(
        sessions,
        partial(get_embedding_provider, settings),
        config,
        reranker_factory=partial(get_reranker, settings),
    )
    askers = {q.asker or args.user_email for q in questions}
    if None in askers:
        raise SystemExit("Questions without a user need --user-email.")
    principals = await _principals(sessions, askers)
    readable = None
    if all(q.user for q in questions):  # labelled dataset: access per user from the manifest
        corpus = load_corpus(with_pages=False)
        readable = {a: corpus.readable_by(a) for a in askers}
    return await evaluate(
        questions,
        retriever,
        principals,
        default_email=args.user_email,
        configs=[CONFIGS[c] for c in args.configs],
        ks=args.k,
        dataset_name=f"{args.dataset.name} ({args.split})",
        readable=readable,
    )


_TUNABLE = {f.name for f in fields(RetrievalConfig)}


def check_baseline(report: Report, baseline: dict[str, Any], max_drop: float) -> list[str]:
    """Regressions against a saved baseline: any metric of any configuration that fell by more
    than `max_drop` (absolute), and any leak at all."""
    problems = []
    previous = {s["config"]: s["metrics"] for s in baseline["summaries"]}
    for s in report.summaries:
        if s.leaks:
            problems.append(f"{s.config}: {s.leaks} leaking searches")
        for metric, old in previous.get(s.config, {}).items():
            new = s.metrics.get(metric)
            if new is not None and old - new > max_drop:
                problems.append(f"{s.config} {metric}: {old:.3f} -> {new:.3f}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        help="default: dev for the labelled dataset, all for any other",
    )
    parser.add_argument("--ids-file", type=Path, help="only the question ids listed in this file")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument(
        "--user-email", help="search as this user when a question names none (sample dataset)"
    )
    for name in ("candidates", "rrf_k", "ef_search", "rerank_candidates"):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=int)
    for name in ("keyword_weight", "vector_weight", "rerank_min_score"):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=float)
    parser.add_argument("--label", default="", help="added to the report name, e.g. chunk300")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    parser.add_argument("--baseline", type=Path, help="fail if a metric drops vs this report")
    parser.add_argument("--max-drop", type=float, default=0.05)
    parser.add_argument("--save-baseline", type=Path, help="also write this run as a baseline")
    parser.add_argument("--no-db", action="store_true", help="don't record the run in eval_runs")
    args = parser.parse_args(argv)
    if args.split is None:
        args.split = "dev" if args.dataset.resolve() == DATASET.resolve() else "all"

    if sys.platform == "win32":  # psycopg's async mode needs a selector event loop on Windows
        report = asyncio.run(_main(args, settings), loop_factory=asyncio.SelectorEventLoop)
    else:
        report = asyncio.run(_main(args, settings))
    report.config |= {
        "split": args.split,
        "embedding_model": settings.embedding_model or settings.embedding_provider,
        "reranker": settings.reranker_model or settings.reranker_provider,
        "chunk_target_tokens": settings.chunk_target_tokens,
        "contextual_header": settings.chunk_contextual_header,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    label = f"-{args.label}" if args.label else ""
    base = args.out / f"{stamp}-{report.git_sha or 'nogit'}-retrieval{label}"
    markdown = render_markdown(report, args.k)
    payload = json.dumps(asdict(report), indent=2)
    base.with_suffix(".md").write_text(markdown, encoding="utf-8")
    base.with_suffix(".json").write_text(payload, encoding="utf-8")
    if args.save_baseline:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(payload, encoding="utf-8")
    if not args.no_db:
        headline = {s.config: s.metrics | {"leaks": s.leaks} for s in report.summaries}
        record_run(
            "retrieval",
            report.dataset,
            args.split,
            report.config,
            headline,
            report.git_sha,
            str(base.with_suffix(".json")),
        )
    print(markdown)
    print(f"Wrote {base}.md and .json")

    status = 1 if any(s.leaks for s in report.summaries) else 0
    if args.baseline:
        problems = check_baseline(
            report, json.loads(args.baseline.read_text(encoding="utf-8")), args.max_drop
        )
        for problem in problems:
            print(f"REGRESSION {problem}", file=sys.stderr)
        status = status or (1 if problems else 0)
    return status


if __name__ == "__main__":
    sys.exit(main())
