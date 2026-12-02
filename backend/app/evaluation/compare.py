"""Put several evaluation reports side by side (ablations).

    python -m app.evaluation.compare ../eval/reports/*-retrieval-*.json
    python -m app.evaluation.compare ../eval/reports/*-answers-dev.json --out ablation.md

Each report becomes one row (one row per configuration for retrieval reports). The settings
that differ between the reports are shown as columns, so it is clear what changed.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

RETRIEVAL_METRICS = ("recall@1", "recall@5", "recall@10", "mrr", "ndcg@10")
ANSWER_METRICS = (
    "correctness_score",
    "groundedness",
    "citation_precision",
    "gold_page_cited",
    "abstention_accuracy",
    "false_refusals",
    "leaks",
    "first_token_p50_ms",
    "total_p95_ms",
    "cost_mean_usd",
)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}" if value <= 1 else f"{value:,.1f}"
    return str(value)


def rows_for(path: Path, report: dict[str, Any]) -> list[dict[str, Any]]:
    config = {k: v for k, v in report.get("config", {}).items() if not isinstance(v, dict | list)}
    if "summaries" in report:  # retrieval report: one row per search configuration
        return [
            {
                "report": path.stem,
                "setup": s["config"],
                "config": config,
                "metrics": s["metrics"]
                | {"leaks": s.get("leaks", 0), "p50_ms": s["latency_p50_ms"]},
            }
            for s in report["summaries"]
        ]
    return [
        {
            "report": path.stem,
            "setup": report.get("split", ""),
            "config": config,
            "metrics": report["summary"],
        }
    ]


def render(rows: Sequence[dict[str, Any]]) -> str:
    keys = sorted({k for r in rows for k in r["config"]})
    varying = [k for k in keys if len({json.dumps(r["config"].get(k)) for r in rows}) > 1]
    answers = any("correctness_score" in r["metrics"] for r in rows)
    metrics = list(ANSWER_METRICS if answers else (*RETRIEVAL_METRICS, "p50_ms", "leaks"))
    header = ["report", "setup", *varying, *metrics]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        cells = [r["report"], r["setup"], *(_fmt(r["config"].get(k)) for k in varying)]
        cells += [_fmt(r["metrics"].get(m)) for m in metrics]
        lines.append("| " + " | ".join(cells) + " |")
    if not varying:
        lines.append("\nNo settings differ between these reports (same configuration).")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    rows = [
        row
        for path in args.reports
        for row in rows_for(path, json.loads(path.read_text(encoding="utf-8")))
    ]
    table = render(rows)
    if args.out:
        args.out.write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
