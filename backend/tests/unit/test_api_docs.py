"""The committed API reference matches the code (regenerate with python -m app.openapi_export)."""

from app import openapi_export


def test_openapi_schema_and_endpoint_table_are_current() -> None:
    assert openapi_export.main(["--check"]) == 0, "run: python -m app.openapi_export"


def test_every_endpoint_says_what_it_does() -> None:
    spec = openapi_export.schema()
    missing = [
        f"{method.upper()} {path}"
        for path, ops in spec["paths"].items()
        for method, op in ops.items()
        if not (op.get("description") or "").strip()
    ]
    assert missing == []
