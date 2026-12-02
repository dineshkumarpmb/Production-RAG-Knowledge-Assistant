"""Download the evaluation corpus listed in eval/corpus/manifest.json.

    python -m app.evaluation.fetch_corpus                 # download and verify
    python -m app.evaluation.fetch_corpus --pin           # record checksums in the manifest

Files go to eval/corpus/public/ (not committed). Each file's SHA-256 is checked against the
manifest, because the labelled questions point at exact pages: if a publisher replaces a
document (the IRS revises its publications every year), its questions may no longer match,
so a changed file is an error unless --allow-changed is given.

PDFs are used as published. The 18F guides are Markdown with site-generator markup; it is
removed (front matter, template tags, HTML) and the clean text is saved as Markdown, plain
text or DOCX (`transform`), so the corpus covers every supported file type.
"""

import argparse
import hashlib
import html
import json
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from docx import Document as DocxDocument

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "eval" / "corpus" / "manifest.json"
OUT = ROOT / "eval" / "corpus" / "public"
USER_AGENT = "rag-knowledge-assistant-eval/1.0 (corpus fetcher)"


# --- Markdown clean-up and conversion ----------------------------------------------------------


def clean_markdown(source: str) -> tuple[str, str | None]:
    """(clean Markdown, title) from an 18F guide page."""
    title = None
    text = source.replace("\r\n", "\n")
    front = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if front:
        found = re.search(r"^title:\s*['\"]?(.+?)['\"]?\s*$", front.group(1), re.M)
        title = found.group(1).strip() if found else None
        text = text[front.end() :]
    text = re.sub(r"\{%.*?%\}", "", text, flags=re.S)  # Nunjucks / Liquid tags
    text = re.sub(r"\{\{.*?\}\}", "", text, flags=re.S)  # template expressions
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    # Table cells and list items in HTML become lines; then drop all remaining tags.
    text = re.sub(r"</(td|th)>\s*", " | ", text, flags=re.I)
    text = re.sub(r"<(br|/p|/tr|/li|/h\d|/div)\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # links keep their text
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if title:
        text = f"# {title}\n\n{text}"
    return text + "\n", title


def markdown_to_text(markdown: str) -> str:
    lines = []
    for line in markdown.splitlines():
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        line = (
            heading.group(2).upper()
            if heading and len(heading.group(1)) == 1
            else (heading.group(2) if heading else line)
        )
        lines.append(re.sub(r"(\*\*|__|`)", "", line))
    return "\n".join(lines).strip() + "\n"


def markdown_to_docx(markdown: str, title: str | None, path: Path) -> None:
    """Headings keep Word heading styles (the DOCX parser builds heading paths from them)."""
    doc = DocxDocument()
    if title:
        doc.core_properties.title = title
    doc.core_properties.author = "18F"
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            doc.add_paragraph(" ".join(paragraph))
            paragraph.clear()

    for raw in markdown.splitlines():
        line = re.sub(r"(\*\*|__|`)", "", raw).rstrip()
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        bullet = re.match(r"^\s*[-*+]\s+(.*)$", line)
        number = re.match(r"^\s*\d+[.)]\s+(.*)$", line)
        if heading:
            flush()
            doc.add_heading(heading.group(2), level=min(len(heading.group(1)), 4))
        elif bullet:
            flush()
            doc.add_paragraph(bullet.group(1), style="List Bullet")
        elif number:
            flush()
            doc.add_paragraph(number.group(1), style="List Number")
        elif not line.strip():
            flush()
        else:
            paragraph.append(line.strip())
    flush()
    doc.save(str(path))


# --- download ---------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(client: httpx.Client, url: str) -> bytes:
    for attempt in range(4):
        try:
            response = client.get(url)
            response.raise_for_status()
            return response.content
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def build(client: httpx.Client, entry: dict[str, Any], target: Path) -> None:
    data = fetch(client, entry["url"])
    transform = entry.get("transform")
    if not transform:
        if entry["file"].endswith(".pdf") and not data.startswith(b"%PDF"):
            raise ValueError(f"{entry['url']} did not return a PDF")
        target.write_bytes(data)
        return
    markdown, title = clean_markdown(data.decode("utf-8"))
    if transform == "markdown-clean-to-md":
        target.write_text(markdown, encoding="utf-8", newline="\n")
    elif transform == "markdown-clean-to-txt":
        target.write_text(markdown_to_text(markdown), encoding="utf-8", newline="\n")
    elif transform == "markdown-clean-to-docx":
        markdown_to_docx(markdown, title, target)
    else:
        raise ValueError(f"unknown transform {transform}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pin", action="store_true", help="write checksums into the manifest")
    parser.add_argument("--allow-changed", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="download even if present")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    changed: list[str] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=120) as c:
        for entry in manifest["documents"]:
            target = args.out / entry["file"]
            if args.refresh or not target.exists():
                build(c, entry, target)
                status = "fetched"
            else:
                status = "cached "
            digest = sha256(target)
            if entry.get("sha256") and entry["sha256"] != digest:
                changed.append(entry["file"])
                status = "CHANGED"
            if args.pin:
                entry["sha256"] = digest
            print(f"{status} {entry['file']} ({target.stat().st_size // 1024} KB)")

    if args.pin:
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Pinned {len(manifest['documents'])} checksums in {args.manifest}")
    if changed and not (args.pin or args.allow_changed):
        print(
            f"\n{len(changed)} file(s) differ from the manifest: {', '.join(changed)}.\n"
            "Their questions may point at the wrong pages. Re-check them, then run with --pin.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
