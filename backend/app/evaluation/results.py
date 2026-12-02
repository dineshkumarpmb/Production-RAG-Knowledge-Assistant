"""The results report: docs/results.md, and the headline table in README.md, generated from
the evaluation reports in eval/reports/. Nothing in them is typed by hand.

    python -m app.evaluation.results            # rewrite both from the newest reports
    python -m app.evaluation.results --check    # exit 1 if they are out of date (CI)

For each section it takes the newest matching report, preferring the frozen test split over
dev, and the 68-document evaluation set over the 4-document sample. Anything not measured yet
is listed as such, with the command that measures it. Rates come with a 95 % Wilson interval,
because with 61 test questions one question moves a rate by 1.6 points.
"""

# ruff: noqa: E501  (long lines are Markdown table rows, clearer kept whole)

import argparse
import csv
import json
import math
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "eval" / "reports"
RESULTS = ROOT / "docs" / "results.md"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

CONFIG_ORDER = ["keyword", "vector", "hybrid", "hybrid+rerank"]
CONFIG_NAMES = {
    "keyword": "Keyword (Postgres full text)",
    "vector": "Vector (embeddings)",
    "hybrid": "Hybrid (RRF)",
    "hybrid+rerank": "Hybrid + rerank",
}
NOT_MEASURED = "Not measured yet"
DASH = chr(0x2013)  # shown for a missing value


@dataclass
class Run:
    path: Path
    data: dict[str, Any]

    @property
    def stamp(self) -> str:
        return self.path.name[:15]  # YYYYMMDD-HHMMSS

    @property
    def label(self) -> str:
        m = re.search(r"-retrieval-(.+)\.json$", self.path.name)
        return m.group(1) if m else ""

    @property
    def dataset(self) -> str:
        return str(self.data.get("dataset", "")).split(" (")[0]

    @property
    def split(self) -> str:
        if "split" in self.data:
            return str(self.data["split"])
        m = re.search(r"\((\w+)\)", str(self.data.get("dataset", "")))
        return m.group(1) if m else "all"

    def source(self) -> str:
        sha = self.data.get("git_sha") or "no git"
        return f"`eval/reports/{self.path.name}` ({self.data.get('created_at', '?')[:10]}, {sha})"


def _load(paths: Iterable[Path]) -> list[Run]:
    runs = []
    for p in sorted(paths):
        try:
            runs.append(Run(p, json.loads(p.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            continue
    return runs


def _rank(run: Run) -> tuple[int, int, str]:
    """Higher is better: the evaluation set over the sample, test over dev, newer over older."""
    return (run.dataset == "qa.jsonl", {"test": 2, "dev": 1}.get(run.split, 0), run.stamp)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95 % Wilson score interval for a proportion; None without observations."""
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(successes: int, n: int) -> str:
    if n == 0:
        return DASH
    interval = wilson(successes, n) or (0.0, 1.0)
    return f"{successes / n:.1%} ({interval[0]:.0%}{DASH}{interval[1]:.0%}, n={n})"


def _num(v: Any, fmt: str = "{:.3f}") -> str:
    return DASH if v is None else fmt.format(v)


def _ms(v: Any) -> str:
    if v is None:
        return DASH
    return f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms"


def _usd(v: Any) -> str:
    return DASH if v is None else (f"${v:.4f}" if v < 0.01 else f"${v:.3f}")


# --- sections --------------------------------------------------------------------------------


def retrieval_section(runs: list[Run]) -> tuple[list[str], dict[str, str]]:
    main = [r for r in runs if not r.label]
    if not main:
        return [
            "## Retrieval",
            "",
            f"_{NOT_MEASURED}._ `docker compose exec api python -m app.evaluation.retrieval --split test`",
        ], {}
    best = max(main, key=_rank)
    ks = [
        k
        for k in (1, 3, 5, 10, 20)
        if any(f"recall@{k}" in s["metrics"] for s in best.data["summaries"])
    ]
    lines = [
        "## Retrieval",
        "",
        f"Source: {best.source()}. Dataset: `{best.dataset}`, split `{best.split}`, "
        f"{best.data.get('answerable', '?')} answerable and {best.data.get('unanswerable', '?')} "
        "unanswerable questions.",
    ]
    if best.dataset != "qa.jsonl":
        lines += [
            "",
            "> **This is the 4-document sample**, not the 68-document evaluation set: too small to "
            "rank configurations (one question is 8 points of Recall@1). Run the evaluation set for real numbers.",
        ]
    header = (
        "| Configuration | "
        + " | ".join(f"Recall@{k}" for k in ks)
        + " | MRR | nDCG@10 | p50 | p95 | Leaks |"
    )
    lines += ["", header, "|---|" + "---:|" * (len(ks) + 5)]
    summaries = {s["config"]: s for s in best.data["summaries"]}
    for name in [c for c in CONFIG_ORDER if c in summaries]:
        s = summaries[name]
        m = s["metrics"]
        leaks = f"{s['leaks']} / {s['leak_checked']}" if s.get("leak_checked") else "not checked"
        lines.append(
            f"| {CONFIG_NAMES.get(name, name)} | "
            + " | ".join(_num(m.get(f"recall@{k}")) for k in ks)
            + f" | {_num(m.get('mrr'))} | {_num(m.get('ndcg@10'))} | {_ms(s['latency_p50_ms'])}"
            f" | {_ms(s['latency_p95_ms'])} | {leaks} |"
        )
    rerank = summaries.get("hybrid+rerank", {})
    if rerank.get("rerank_p50_ms") is not None:
        lines += [
            "",
            f"Reranking alone: p50 {_ms(rerank['rerank_p50_ms'])}, p95 {_ms(rerank.get('rerank_p95_ms'))}.",
        ]
    config = best.data.get("config", {})
    lines += [
        "",
        "Settings: " + ", ".join(f"`{k}={v}`" for k, v in config.items() if k != "ks") + ".",
    ]

    headline = {}
    if "hybrid+rerank" in summaries:
        m = summaries["hybrid+rerank"]["metrics"]
        headline = {
            "Recall@5 (hybrid + rerank)": _num(m.get("recall@5")),
            "MRR (hybrid + rerank)": _num(m.get("mrr")),
            "nDCG@10 (hybrid + rerank)": _num(m.get("ndcg@10")),
        }
    return lines, {**headline, "_retrieval_dataset": f"{best.dataset} ({best.split})"}


def ablation_section(runs: list[Run]) -> list[str]:
    labelled = [r for r in runs if r.label and r.dataset == "qa.jsonl"]
    lines = ["## Ablations", ""]
    if not labelled:
        return [
            *lines,
            f"_{NOT_MEASURED}._ Each changes one setting and is run on the dev split with a label, "
            "e.g. `retrieval --split dev --rrf-k 30 --label rrf30`; see eval/README.md (Ablations).",
        ]
    lines += [
        "Hybrid + rerank on each labelled run (dev split unless stated); the setting that "
        "differs from the defaults is in the label.",
        "",
        "| Run | Split | Recall@5 | MRR | nDCG@10 | p50 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in sorted(labelled, key=lambda r: r.label):
        s = {x["config"]: x for x in r.data["summaries"]}.get("hybrid+rerank")
        if s is None:
            continue
        m = s["metrics"]
        lines.append(
            f"| `{r.label}` | {r.split} | {_num(m.get('recall@5'))} | {_num(m.get('mrr'))} "
            f"| {_num(m.get('ndcg@10'))} | {_ms(s['latency_p50_ms'])} |"
        )
    return lines


def answers_section(runs: list[Run]) -> tuple[list[str], dict[str, str]]:
    lines = ["## Answers", ""]
    if not runs:
        return [
            *lines,
            f"_{NOT_MEASURED}._ Needs `ANTHROPIC_API_KEY`: `docker compose exec api python -m "
            "app.evaluation.answers --split test --batch` (prints a cost estimate and asks first).",
        ], {}
    best = max(runs, key=_rank)
    results = best.data["results"]
    s = best.data["summary"]
    cfg = best.data.get("config", {})
    answerable = [r for r in results if r["answerable"]]
    refusable = [r for r in results if not r["answerable"]]
    judged = [r for r in answerable if r.get("verdict")]
    correct = sum(r["verdict"] == "correct" for r in judged)
    partial = sum(r["verdict"] == "partially_correct" for r in judged)
    cited = [r for r in answerable if not r["abstained"]]
    lines += [
        f"Source: {best.source()}. Split `{best.split}`: {len(answerable)} answerable and "
        f"{len(refusable)} unanswerable or permission-restricted questions. Answer model "
        f"`{cfg.get('model', '?')}` (effort `{cfg.get('effort', '?')}`), judge `{cfg.get('judge_model', '?')}`.",
        "",
        "| Metric | Value (95 % interval, n) |",
        "|---|---:|",
        f"| Correct (judge) | {_rate(correct, len(judged))} |",
        f"| Correct or partially correct | {_rate(correct + partial, len(judged))} |",
        f"| Correctness score (partial = ½) | {_num(s.get('correctness_score'), '{:.1%}')} |",
        f"| Groundedness (claims supported by the passages) | {_num(s.get('groundedness'), '{:.1%}')} |",
        f"| Citation precision (citations that support their sentence) | {_num(s.get('citation_precision'), '{:.1%}')} |",
        f"| Citation recall (a gold page is cited) | {_rate(sum(bool(r.get('gold_page_cited')) for r in cited), len(cited))} |",
        f"| Page accuracy (citations on a gold page) | {_num(s.get('page_accuracy'), '{:.1%}')} |",
        f"| Context recall (a gold page reached the model) | {_rate(sum(bool(r.get('context_recall')) for r in answerable), len(answerable))} |",
        f"| Abstention on unanswerable / restricted | {_rate(sum(r['abstained'] for r in refusable), len(refusable))} |",
        f"| False refusals on answerable | {_rate(sum(r['abstained'] for r in answerable), len(answerable))} |",
        f"| **Permission leaks** (questions with a leaked document) | **{s.get('leaks', 0)} of {len(results)}** |",
        f"| Errors | {s.get('errors', 0)} |",
    ]
    headline = {
        "Correct answers (judge)": _rate(correct, len(judged)),
        "Groundedness": _num(s.get("groundedness"), "{:.1%}"),
        "Citation precision": _num(s.get("citation_precision"), "{:.1%}"),
        "Abstention on unanswerable": _rate(sum(r["abstained"] for r in refusable), len(refusable)),
        "Permission leaks": f"{s.get('leaks', 0)} of {len(results)} questions",
        "Time to first token p50 / p95": f"{_ms(s.get('first_token_p50_ms'))} / {_ms(s.get('first_token_p95_ms'))}",
        "Cost per question, mean / p95": f"{_usd(s.get('cost_mean_usd'))} / {_usd(s.get('cost_p95_usd'))}",
    }
    if len(runs) > 1:
        lines += [
            "",
            "### By configuration",
            "",
            "| Run | Model | Effort | Top-k | Correctness | Groundedness | First token p50 | $/question |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in sorted(runs, key=lambda r: r.stamp):
            c, x = r.data.get("config", {}), r.data["summary"]
            lines.append(
                f"| {r.stamp} ({r.split}) | `{c.get('model')}` | {c.get('effort')} | {c.get('top_k')} "
                f"| {_num(x.get('correctness_score'), '{:.1%}')} | {_num(x.get('groundedness'), '{:.1%}')} "
                f"| {_ms(x.get('first_token_p50_ms'))} | {_usd(x.get('cost_mean_usd'))} |"
            )
    by_type = best.data.get("by_type", {})
    if by_type:
        lines += [
            "",
            "### By question type",
            "",
            "| Type | n | Correctness | Abstention |",
            "|---|---:|---:|---:|",
        ]
        for t, v in sorted(by_type.items()):
            lines.append(
                f"| {t} | {v.get('questions', DASH)} | {_num(v.get('correctness_score'), '{:.1%}')} "
                f"| {_num(v.get('abstention_accuracy'), '{:.1%}')} |"
            )
    lines += [
        "",
        "## Latency and cost (answer evaluation)",
        "",
        "| | p50 | p95 |",
        "|---|---:|---:|",
        f"| Time to first token | {_ms(s.get('first_token_p50_ms'))} | {_ms(s.get('first_token_p95_ms'))} |",
        f"| Complete answer | {_ms(s.get('total_p50_ms'))} | {_ms(s.get('total_p95_ms'))} |",
        "",
        "| Cost per question | Mean | p95 |",
        "|---|---:|---:|",
        f"| Total | {_usd(s.get('cost_mean_usd'))} | {_usd(s.get('cost_p95_usd'))} |",
        f"| LLM (answer + follow-up rewriting) | {_usd(s.get('cost_llm_mean_usd'))} | |",
        f"| Reranking (hosted only; local is free) | {_usd(s.get('cost_rerank_mean_usd'))} | |",
        "",
        f"Judging this run cost {_usd(s.get('judge_cost_total_usd'))} in total (not part of the per-question cost). "
        "Query embeddings are not itemised: free with the local model, about $0.000001 a question with Voyage.",
    ]
    return lines, headline


def agreement_section(paths: Sequence[Path]) -> list[str]:
    lines = ["## Judge reliability", ""]
    if not paths:
        return [
            *lines,
            f"_{NOT_MEASURED}._ Hand-label at least 50 answers, then `python -m app.evaluation.judges "
            "agreement --run <answers run>.json --labels labels.jsonl` (eval/README.md).",
        ]
    p = max(paths)
    a = json.loads(p.read_text(encoding="utf-8"))
    kappa = a.get("cohen_kappa")
    return [
        *lines,
        f"Source: `eval/reports/{p.name}` (run `{a.get('run', '?')}`, labels `{a.get('labels', '?')}`).",
        "",
        "| Items | Exact agreement | Cohen's kappa | Pass/fail agreement |",
        "|---:|---:|---:|---:|",
        f"| {a['items']} | {a['exact_agreement']:.1%} | {_num(kappa, '{:.2f}')} | {a['pass_fail_agreement']:.1%} |",
        "",
        f"Disagreements: {', '.join(a.get('disagreements', [])) or 'none'}.",
    ]


def loadtest_section(stats: Sequence[Path]) -> list[str]:
    lines = ["## Load test", ""]
    if not stats:
        return [
            *lines,
            f"_{NOT_MEASURED}._ 20 simulated users with `LLM_PROVIDER=simulated`; procedure in "
            "docs/performance.md (writes `eval/reports/loadtest/<name>_stats.csv`).",
        ]
    p = max(stats)
    rows = {r["Name"]: r for r in csv.DictReader(p.open(encoding="utf-8"))}
    lines += [
        f"Source: `eval/reports/loadtest/{p.name}`. Answers come from the simulated generator: these "
        "are this system's latencies, not Claude's.",
        "",
        "| Request | Count | Failures | p50 | p95 | p99 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ["chat: sources", "chat: first token", "chat: complete", "/search", "Aggregated"]:
        if name in rows:
            r = rows[name]
            n, f = int(r["Request Count"]), int(r["Failure Count"])
            lines.append(
                f"| {name if name != 'Aggregated' else '**All**'} | {n} | {f} ({f / n:.1%}) "
                f"| {_ms(float(r['50%']))} | {_ms(float(r['95%']))} | {_ms(float(r['99%']))} |"
            )
    return lines


# --- assembly --------------------------------------------------------------------------------


def build(reports: Path = REPORTS) -> tuple[str, str]:
    retrieval_runs = _load(reports.glob("*-retrieval*.json"))
    answer_runs = _load(
        p for p in reports.glob("*-answers-*.json") if not p.name.endswith("-agreement.json")
    )
    agreements = sorted(reports.glob("*-agreement.json"))
    loadtests = (
        sorted((reports / "loadtest").glob("*_stats.csv"))
        if (reports / "loadtest").exists()
        else []
    )

    retrieval, r_head = retrieval_section(retrieval_runs)
    answers, a_head = answers_section(answer_runs)
    doc = [
        "# Results",
        "",
        "Generated by `python -m app.evaluation.results` from the reports in `eval/reports/`; do not edit "
        "by hand. How each number is measured: [evaluation methodology](evaluation.md).",
        "",
        *retrieval,
        "",
        *answers,
        "",
        *agreement_section(agreements),
        "",
        *loadtest_section(loadtests),
        "",
        *ablation_section(retrieval_runs),
    ]
    dataset = r_head.pop("_retrieval_dataset", None)
    head = {**r_head, **a_head}
    readme = [START, ""]
    if head:
        readme += [
            "| Measure | Result |",
            "|---|---:|",
            *(f"| {k} | {v} |" for k, v in head.items()),
            "",
        ]
        notes = []
        if dataset and not dataset.startswith("qa.jsonl"):
            notes.append(
                "Retrieval figures are from the 4-document sample, not the 68-document evaluation set."
            )
        if not a_head:
            notes.append("Answer quality, latency and cost are not measured yet.")
        readme.append(" ".join(notes))
    else:
        readme.append("Not measured yet.")
    readme += [
        "",
        "Full tables, intervals and sources: [docs/results.md](docs/results.md).",
        "",
        END,
    ]
    return "\n".join(doc) + "\n", "\n".join(readme)


def _replace_block(text: str, block: str) -> str:
    if START not in text or END not in text:
        raise SystemExit(f"README.md has no {START} ... {END} block")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    return before + block + after


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--check", action="store_true", help="fail if the files are out of date")
    args = parser.parse_args(argv)
    doc, block = build(args.reports)
    readme = _replace_block(README.read_text(encoding="utf-8"), block)
    current = (
        RESULTS.read_text(encoding="utf-8") if RESULTS.exists() else "",
        README.read_text(encoding="utf-8"),
    )
    if args.check:
        stale = [
            n
            for n, (new, old) in {
                "docs/results.md": (doc, current[0]),
                "README.md": (readme, current[1]),
            }.items()
            if new.replace("\r\n", "\n") != old.replace("\r\n", "\n")
        ]
        if stale:
            print(f"Out of date: {', '.join(stale)}. Run python -m app.evaluation.results")
            return 1
        print("Results are up to date.")
        return 0
    RESULTS.write_text(doc, encoding="utf-8", newline="\n")
    README.write_text(readme, encoding="utf-8", newline="\n")
    print(f"Wrote {RESULTS} and the results block in {README}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
