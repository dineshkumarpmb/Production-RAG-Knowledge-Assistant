"""Write the API reference from the code: docs/openapi.json (the full OpenAPI schema) and the
endpoint table in docs/api.md.

    python -m app.openapi_export            # rewrite both
    python -m app.openapi_export --check    # exit 1 if either is out of date (a test runs this)
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "docs" / "openapi.json"
GUIDE = ROOT / "docs" / "api.md"
START, END = "<!-- endpoints:start -->", "<!-- endpoints:end -->"
TAG_ORDER = ["auth", "documents", "search", "chat", "directory", "admin", "health"]


def schema() -> dict[str, Any]:
    # Fixed settings, so the schema doesn't depend on the local environment.
    settings = Settings(_env_file=None, log_json=False)
    return create_app(settings).openapi()


def schema_text(spec: dict[str, Any]) -> str:
    return json.dumps(spec, indent=2, sort_keys=True) + "\n"


def _purpose(op: dict[str, Any]) -> str:
    text = (op.get("description") or "").strip()
    first = text.split("\n\n")[0].replace("\n", " ") if text else ""
    return first or op.get("summary", "")


def endpoint_table(spec: dict[str, Any]) -> str:
    rows: dict[str, list[str]] = {}
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            tag = (op.get("tags") or ["other"])[-1 if path.startswith("/admin") else 0]
            purpose = _purpose(op).replace("|", "\\|")
            rows.setdefault(tag, []).append(f"| `{method.upper()}` | `{path}` | {purpose} |")
    lines = [START, ""]
    for tag in sorted(rows, key=lambda t: TAG_ORDER.index(t) if t in TAG_ORDER else 99):
        lines += [f"### {tag.capitalize()}", "", "| Method | Path | Purpose |", "|---|---|---|"]
        lines += rows[tag] + [""]
    return "\n".join([*lines, END])


def _with_table(guide: str, table: str) -> str:
    before, rest = guide.split(START, 1)
    _, after = rest.split(END, 1)
    return before + table + after


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    spec = schema()
    new_schema = schema_text(spec)
    new_guide = _with_table(GUIDE.read_text(encoding="utf-8"), endpoint_table(spec))
    if args.check:
        old_schema = SCHEMA.read_text(encoding="utf-8") if SCHEMA.exists() else ""
        old_guide = GUIDE.read_text(encoding="utf-8")
        stale = [
            name
            for name, new, old in (
                ("docs/openapi.json", new_schema, old_schema),
                ("docs/api.md", new_guide, old_guide),
            )
            if new.replace("\r\n", "\n") != old.replace("\r\n", "\n")
        ]
        if stale:
            print(f"Out of date: {', '.join(stale)}. Run python -m app.openapi_export")
            return 1
        return 0
    SCHEMA.write_text(new_schema, encoding="utf-8", newline="\n")
    GUIDE.write_text(new_guide, encoding="utf-8", newline="\n")
    print(f"Wrote {SCHEMA} and the endpoint table in {GUIDE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
