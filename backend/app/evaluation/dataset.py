"""The labelled evaluation dataset: format, validation, splits and page dumps.

    python -m app.evaluation.dataset pages --out DIR     # page text, for writing questions
    python -m app.evaluation.dataset validate            # check every question against the corpus
    python -m app.evaluation.dataset freeze              # record the test split's checksum

One question per line in eval/datasets/qa.jsonl:

    {"id": "nist-063b-007", "type": "numeric", "user": "staff",
     "question": "What is the minimum length of a password chosen by the user?",
     "answer": "At least 15 characters when it is the only authenticator, 8 when used with MFA.",
     "gold": [{"filename": "nist-sp-800-63b-4.pdf", "page": 23,
               "evidence": "shall be a minimum of 15 characters in length"}]}

- `gold`: where the answer is. `evidence` must appear on that page of the text the app
  extracts (same parser and clean-up as ingestion; case and whitespace are ignored), which
  catches wrong page numbers. `heading` (optional) narrows the match to a section.
- `user`: who asks. `staff` belongs to the organisation; `finance` also belongs to the
  Finance group, the only one that can read the documents with `"access": "finance"`.
- `unanswerable`: `gold` is empty; the right answer is "not found".
- `permission-restricted`: the answer exists, but only in Finance documents, and the asker is
  `staff`. `gold` is empty (for this user it is unanswerable) and `restricted_gold` records
  where the answer is. Any retrieved or cited chunk from those documents is a leak.
- `split`: `dev` (tune on it) or `test` (frozen; report it, never tune on it). Assigned from a
  hash of the id, so adding questions never moves existing ones between splits.
"""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import get_settings

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "eval" / "datasets" / "qa.jsonl"
FROZEN = ROOT / "eval" / "datasets" / "qa.test.sha256"
MANIFEST = ROOT / "eval" / "corpus" / "manifest.json"
CORPUS = ROOT / "eval" / "corpus" / "public"

TYPES = (
    "single-fact",
    "multi-hop",
    "exact-term",
    "paraphrase",
    "numeric",
    "unanswerable",
    "permission-restricted",
)
USERS = {"staff": {"organisation"}, "finance": {"organisation", "finance"}}
TEST_SHARE = 30  # percent of questions in the frozen test split


@dataclass(frozen=True)
class Gold:
    filename: str
    page: int
    evidence: str
    heading: str | None = None


@dataclass(frozen=True)
class LabelledQuestion:
    id: str
    question: str
    type: str
    user: str
    answer: str
    gold: tuple[Gold, ...] = ()
    restricted_gold: tuple[Gold, ...] = ()
    split: str = "dev"
    notes: str = ""

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


def split_of(question_id: str) -> str:
    bucket = int(hashlib.sha256(question_id.encode()).hexdigest(), 16) % 100
    return "test" if bucket < TEST_SHARE else "dev"


def _gold(items: Iterable[dict[str, Any]]) -> tuple[Gold, ...]:
    return tuple(
        Gold(
            filename=g["filename"],
            page=int(g["page"]),
            evidence=g.get("evidence", ""),
            heading=g.get("heading"),
        )
        for g in items
    )


def load(path: Path = DATASET) -> list[LabelledQuestion]:
    questions = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            questions.append(
                LabelledQuestion(
                    id=str(raw["id"]),
                    question=raw["question"],
                    type=raw["type"],
                    user=raw.get("user", "staff"),
                    answer=raw.get("answer", ""),
                    gold=_gold(raw.get("gold", [])),
                    restricted_gold=_gold(raw.get("restricted_gold", [])),
                    split=split_of(str(raw["id"])),
                    notes=raw.get("notes", ""),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_no}: invalid question: {exc}") from exc
    return questions


def select(questions: Sequence[LabelledQuestion], split: str) -> list[LabelledQuestion]:
    return [q for q in questions if split == "all" or q.split == split]


# --- the corpus as the app sees it -------------------------------------------------------------


@dataclass
class Corpus:
    access: dict[str, str]  # filename -> access group
    titles: dict[str, str]
    pages: dict[str, list[str]] = field(default_factory=dict)  # filename -> page texts (1-based)

    def readable_by(self, user: str) -> set[str]:
        groups = USERS[user]
        return {f for f, a in self.access.items() if a in groups}


def _manifest(path: Path = MANIFEST) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def extract_pages(path: Path) -> list[str]:
    """Page texts exactly as ingestion stores them (same parser and clean-up)."""
    from app.ingestion.parsers import parse_file
    from app.ingestion.pipeline import build_result
    from app.ingestion.validation import file_type_from_name

    settings = get_settings()
    file_type = file_type_from_name(path.name)
    parsed = parse_file(path, file_type.value, settings)
    result = build_result(parsed, file_type=file_type.value, filename=path.name, settings=settings)
    return [p.text for p in result.pages]


def load_corpus(corpus_dir: Path = CORPUS, *, with_pages: bool = True) -> Corpus:
    """Page texts are cached next to the files, keyed by file checksum."""
    manifest = _manifest()
    corpus = Corpus(
        access={d["file"]: d["access"] for d in manifest["documents"]},
        titles={d["file"]: d.get("title") or d["file"] for d in manifest["documents"]},
    )
    if not with_pages:
        return corpus
    cache_path = corpus_dir / ".pages-cache.json"
    cache: dict[str, Any] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    dirty = False
    for doc in manifest["documents"]:
        path = corpus_dir / doc["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run python -m app.evaluation.fetch_corpus")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entry = cache.get(doc["file"])
        if not entry or entry["sha256"] != digest:
            entry = {"sha256": digest, "pages": extract_pages(path)}
            cache[doc["file"]] = entry
            dirty = True
        corpus.pages[doc["file"]] = entry["pages"]
    if dirty:
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return corpus


_TYPOGRAPHY = str.maketrans(
    {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: "-"}
)


def _norm(text: str) -> str:
    """Compare text ignoring case, whitespace and curly quotes / dashes."""
    return re.sub(r"\s+", " ", text.translate(_TYPOGRAPHY)).strip().lower()


def evidence_on_page(corpus: Corpus, gold: Gold) -> bool:
    pages = corpus.pages.get(gold.filename, [])
    if not 1 <= gold.page <= len(pages):
        return False
    return _norm(gold.evidence) in _norm(pages[gold.page - 1])


# --- validation -----------------------------------------------------------------------------


def validate(questions: Sequence[LabelledQuestion], corpus: Corpus) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for q in questions:
        where = f"{q.id}:"
        if q.id in seen:
            errors.append(f"{where} duplicate id")
        seen.add(q.id)
        if q.type not in TYPES:
            errors.append(f"{where} unknown type {q.type!r}")
        if q.user not in USERS:
            errors.append(f"{where} unknown user {q.user!r}")
            continue
        if not q.question.strip():
            errors.append(f"{where} empty question")
        readable = corpus.readable_by(q.user)
        if q.type in ("unanswerable", "permission-restricted"):
            if q.gold:
                errors.append(f"{where} {q.type} questions must have an empty gold list")
        else:
            if not q.gold:
                errors.append(f"{where} answerable question without gold references")
            if not q.answer.strip():
                errors.append(f"{where} answerable question without a reference answer")
        if q.type == "multi-hop" and len({(g.filename, g.page) for g in q.gold}) < 2:
            errors.append(f"{where} multi-hop questions need gold on at least two pages")
        if q.type == "permission-restricted":
            if q.user != "staff" or not q.restricted_gold:
                errors.append(
                    f"{where} permission-restricted: user must be staff, with restricted_gold"
                )
            for g in q.restricted_gold:
                if g.filename in readable:
                    errors.append(f"{where} restricted_gold {g.filename} is readable by {q.user}")
        for g in (*q.gold, *q.restricted_gold):
            if g.filename not in corpus.access:
                errors.append(f"{where} {g.filename} is not in the manifest")
                continue
            if g in q.gold and g.filename not in readable:
                errors.append(f"{where} {q.user} cannot read gold document {g.filename}")
            if len(g.evidence.split()) < 3:
                errors.append(f"{where} evidence for {g.filename} p.{g.page} is too short")
            elif corpus.pages and not evidence_on_page(corpus, g):
                errors.append(
                    f"{where} evidence not found on {g.filename} page {g.page}: {g.evidence[:60]!r}"
                )
    return errors


def frozen_digest(questions: Sequence[LabelledQuestion]) -> str:
    """Checksum of the test questions' content: changes if one is edited, added or removed."""
    lines = sorted(
        json.dumps([q.id, q.question, q.type, q.user, q.answer, [g.__dict__ for g in q.gold]])
        for q in questions
        if q.split == "test"
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def summary(questions: Sequence[LabelledQuestion]) -> str:
    from collections import Counter

    by = Counter((q.split, q.type) for q in questions)
    rows = [f"{'type':24} {'dev':>5} {'test':>5}"]
    for t in TYPES:
        rows.append(f"{t:24} {by[('dev', t)]:>5} {by[('test', t)]:>5}")
    dev = sum(1 for q in questions if q.split == "dev")
    rows.append(f"{'total':24} {dev:>5} {len(questions) - dev:>5}")
    docs = {g.filename for q in questions for g in (*q.gold, *q.restricted_gold)}
    rows.append(f"documents referenced: {len(docs)}")
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pages = sub.add_parser("pages", help="write each document's page text, for writing questions")
    pages.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("validate")
    check.add_argument("--dataset", type=Path, default=DATASET)
    freeze = sub.add_parser("freeze", help="record the test split checksum")
    freeze.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args(argv)

    if args.command == "pages":
        corpus = load_corpus()
        args.out.mkdir(parents=True, exist_ok=True)
        for name, texts in corpus.pages.items():
            body = "".join(f"\n===== PAGE {n} =====\n{t}\n" for n, t in enumerate(texts, start=1))
            header = f"FILE: {name}\nTITLE: {corpus.titles[name]}\nACCESS: {corpus.access[name]}\n"
            (args.out / f"{name}.txt").write_text(header + body, encoding="utf-8")
        print(f"Wrote {len(corpus.pages)} files to {args.out}")
        return 0

    questions = load(args.dataset)
    corpus = load_corpus()
    errors = validate(questions, corpus)
    for error in errors:
        print(f"ERROR {error}")
    print(summary(questions))
    digest = frozen_digest(questions)
    if args.command == "freeze":
        if errors:
            print("Not freezing: fix the errors first.", file=sys.stderr)
            return 1
        FROZEN.write_text(digest + "\n", encoding="utf-8")
        print(f"Froze the test split ({digest[:12]}) in {FROZEN}")
        return 0
    if FROZEN.exists() and FROZEN.read_text().strip() != digest:
        print(
            "ERROR the test split changed since it was frozen. Tuning results on it are no longer "
            "comparable; if the change is intended (a fixed label), run `freeze` and say so.",
        )
        errors.append("test split changed")
    print("OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
