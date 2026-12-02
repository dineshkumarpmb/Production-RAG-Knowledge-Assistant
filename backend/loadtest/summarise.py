"""Turn a Locust CSV run (`--csv <prefix>`) into a Markdown table for the load-test report.

python loadtest/summarise.py ../eval/reports/loadtest/run > table.md
"""

import csv
import sys
from pathlib import Path

ORDER = [
    "chat: sources",
    "chat: first token",
    "chat: complete",
    "/chat/[id]/messages",
    "/search",
    "/documents",
    "/chat (list)",
    "/chat",
    "/auth/login",
    "Aggregated",
]


def main(prefix: str) -> int:
    path = Path(f"{prefix}_stats.csv")
    rows = {r["Name"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}
    print("| Request | Count | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Req/s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in [n for n in ORDER if n in rows] + sorted(set(rows) - set(ORDER)):
        r = rows[name]
        count, failures = int(r["Request Count"]), int(r["Failure Count"])
        rate = f"{failures / count:.1%}" if count else "-"
        label = "**All requests**" if name == "Aggregated" else f"`{name}`"
        print(
            f"| {label} | {count} | {failures} ({rate}) | {r['50%']} | {r['95%']} | {r['99%']}"
            f" | {float(r['Max Response Time']):.0f} | {float(r['Requests/s']):.2f} |"
        )
    failures_csv = Path(f"{prefix}_failures.csv")
    if failures_csv.exists():
        failed = list(csv.DictReader(failures_csv.open(encoding="utf-8")))
        if failed:
            print("\nFailures:\n")
            for f in failed:
                print(f"- `{f['Name']}`: {f['Error']} ({f['Occurrences']}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
