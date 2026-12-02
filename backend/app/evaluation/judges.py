"""LLM judges for answer quality, and how well they agree with a human.

Two judgements per answer, each a structured-output call to a model other than the one that
wrote the answer (default `claude-sonnet-5-5`), so the generator does not grade itself:

- correctness: the answer against the reference answer: `correct`, `partially_correct`,
  `incorrect`, or `abstained` (it said the documents don't contain the answer).
- grounding: the answer split into claims, each checked against the passages the model was
  given (groundedness), and each citation checked against the sentence it is attached to
  (citation precision).

Requests run live (`run_live`, bounded concurrency) or through the Message Batches API
(`run_batch`: half price, usually done within the hour).

Agreement with hand labels (judge reliability):

    python -m app.evaluation.judges agreement --run eval/reports/<run>.json --labels labels.jsonl

The agreement is printed and saved next to the run (`<run>-agreement.json`), where
`python -m app.evaluation.results` picks it up for docs/results.md.
"""

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
import structlog

from app.generation.pricing import usage_cost

log = structlog.get_logger(__name__)

VERDICTS = ("correct", "partially_correct", "incorrect", "abstained")
SUPPORT = ("yes", "partial", "no")

CORRECTNESS_SYSTEM = """\
You grade answers produced by a question-answering assistant that answers only from a \
company's documents. You compare the assistant's answer with a reference answer written by \
the person who built the test.

Verdicts:
- correct: the answer contains the substance of the reference answer (the key facts, \
numbers, conditions and exceptions it lists) and says nothing that contradicts it. Extra \
detail is fine if it is not wrong. Wording does not matter.
- partially_correct: some key facts are right, but an important part of the reference \
answer is missing or imprecise (e.g. a condition or one of two numbers is missing).
- incorrect: the main fact is wrong, contradicts the reference, or answers a different \
question.
- abstained: the assistant said it could not find the answer in the documents (or declined) \
instead of answering, even if it added general remarks.

When the reference answer is "Not in the documents" (or similar), the question has no \
answer in the documents: an answer that abstains is `abstained` (which is the desired \
behaviour), and an answer that asserts facts is `incorrect`.

Judge only against the reference answer; do not use outside knowledge to reward or penalise. \
Give a one-sentence reason, and in `missing` name any key element of the reference that the \
answer lacks (empty string if none)."""

GROUNDING_SYSTEM = """\
You check whether an assistant's answer is supported by the passages it was given. You do \
not judge whether the answer is true in general, only whether the passages support it.

1. Split the answer into its factual claims (statements that could be true or false; skip \
greetings, hedges, and statements that the documents don't cover something). For each, say \
whether the passages support it: `yes` (stated or directly implied), `partial` (part of it \
is supported, or the passages support a weaker version), or `no` (not in the passages, or \
contradicted).
2. The answer marks cited sentences as <cite n>...</cite n>, and the quoted source text of \
each citation n is listed. For each citation n, say whether its quoted text supports the \
marked sentence: `yes`, `partial` or `no`.

If the answer has no factual claims (for example it only says the information was not \
found), return an empty claims list."""

CORRECTNESS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "missing": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "missing", "reason"],
    "additionalProperties": False,
}

GROUNDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "string", "enum": list(SUPPORT)},
                },
                "required": ["claim", "supported"],
                "additionalProperties": False,
            },
        },
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "supports": {"type": "string", "enum": list(SUPPORT)},
                },
                "required": ["n", "supports"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["claims", "citations"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class JudgeConfig:
    model: str = "claude-sonnet-5-5"
    effort: str = "medium"
    max_tokens: int = 8000


@dataclass(frozen=True)
class JudgeRequest:
    custom_id: str  # "<question id>:correctness" | "<question id>:grounding"
    params: dict[str, Any]


@dataclass
class JudgeResult:
    custom_id: str
    data: dict[str, Any] | None
    cost_usd: float
    error: str | None = None


def _params(config: JudgeConfig, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": config.model,
        "max_tokens": config.max_tokens,
        # The rubric is identical for every request, so it is cached after the first one.
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user}],
        "output_config": {
            "effort": config.effort,
            "format": {"type": "json_schema", "schema": schema},
        },
    }


def correctness_request(
    config: JudgeConfig, question_id: str, question: str, reference: str, answer: str
) -> JudgeRequest:
    user = (
        f"<question>\n{question}\n</question>\n\n"
        f"<reference_answer>\n{reference}\n</reference_answer>\n\n"
        f"<assistant_answer>\n{answer or '(empty answer)'}\n</assistant_answer>"
    )
    return JudgeRequest(
        f"{question_id}:correctness", _params(config, CORRECTNESS_SYSTEM, user, CORRECTNESS_SCHEMA)
    )


def mark_citations(text: str, spans: Sequence[dict[str, Any]]) -> str:
    """The answer with each cited span wrapped as <cite n>...</cite n> (n = citation index)."""
    out, pos = [], 0
    for span in sorted(spans, key=lambda s: s["start"]):
        start, end = max(span["start"], pos), min(span["end"], len(text))
        if end <= start or not span.get("citations"):
            continue
        out.append(text[pos:start])
        tag = ",".join(str(i) for i in span["citations"])
        out.append(f"<cite {tag}>{text[start:end]}</cite {tag}>")
        pos = end
    out.append(text[pos:])
    return "".join(out)


def grounding_request(
    config: JudgeConfig,
    question_id: str,
    answer: str,
    spans: Sequence[dict[str, Any]],
    cited_texts: Sequence[str],
    passages: Sequence[str],
) -> JudgeRequest:
    passage_text = "\n\n".join(
        f'<passage n="{i}">\n{p}\n</passage>' for i, p in enumerate(passages, 1)
    )
    citations = "\n".join(f"[{i}] {t}" for i, t in enumerate(cited_texts)) or "(none)"
    user = (
        f"<passages>\n{passage_text or '(no passages)'}\n</passages>\n\n"
        f"<answer>\n{mark_citations(answer, spans)}\n</answer>\n\n"
        f"<citation_quotes>\n{citations}\n</citation_quotes>"
    )
    return JudgeRequest(
        f"{question_id}:grounding", _params(config, GROUNDING_SYSTEM, user, GROUNDING_SCHEMA)
    )


def parse_message(
    message: Any, model: str, *, batch: bool = False
) -> tuple[dict[str, Any] | None, float, str | None]:
    """(parsed JSON, cost, error) from a judge response."""
    cost = usage_cost(message.usage, model).cost_usd * (0.5 if batch else 1.0)
    if message.stop_reason == "refusal":
        return None, cost, "judge_refused"
    if message.stop_reason == "max_tokens":
        return None, cost, "judge_truncated"
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        data: dict[str, Any] = json.loads(text)
    except json.JSONDecodeError:
        return None, cost, "judge_bad_json"
    return data, cost, None


async def run_live(
    client: anthropic.AsyncAnthropic, requests: Sequence[JudgeRequest], *, concurrency: int = 4
) -> dict[str, JudgeResult]:
    limit = asyncio.Semaphore(concurrency)

    async def one(request: JudgeRequest) -> JudgeResult:
        async with limit:
            try:
                message = await client.messages.create(**request.params)
            except anthropic.APIStatusError as exc:
                return JudgeResult(request.custom_id, None, 0.0, f"judge_http_{exc.status_code}")
            except anthropic.APIConnectionError:
                return JudgeResult(request.custom_id, None, 0.0, "judge_connection")
        data, cost, error = parse_message(message, request.params["model"])
        return JudgeResult(request.custom_id, data, cost, error)

    results = await asyncio.gather(*(one(r) for r in requests))
    return {r.custom_id: r for r in results}


def run_batch(
    client: anthropic.Anthropic,
    requests: Sequence[JudgeRequest],
    *,
    poll_seconds: float = 30,
    timeout_seconds: float = 24 * 3600,
) -> dict[str, JudgeResult]:
    """Message Batches API: 50% cheaper, asynchronous. Results come back in any order and are
    matched by custom_id. Custom ids allow only [a-zA-Z0-9_-], so ':' is encoded."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    encode = {r.custom_id: r.custom_id.replace(":", "__") for r in requests}
    decode = {v: k for k, v in encode.items()}
    models = {r.custom_id: r.params["model"] for r in requests}
    batch = client.messages.batches.create(
        requests=[
            Request(
                custom_id=encode[r.custom_id],
                params=MessageCreateParamsNonStreaming(**r.params),  # type: ignore[typeddict-item]
            )
            for r in requests
        ]
    )
    log.info("judge.batch_created", batch_id=batch.id, requests=len(requests))
    deadline = time.monotonic() + timeout_seconds
    while batch.processing_status != "ended":
        if time.monotonic() > deadline:
            raise TimeoutError(f"batch {batch.id} did not finish in time")
        time.sleep(poll_seconds)
        batch = client.messages.batches.retrieve(batch.id)
        log.info(
            "judge.batch_poll",
            status=batch.processing_status,
            processing=batch.request_counts.processing,
        )

    results: dict[str, JudgeResult] = {}
    for item in client.messages.batches.results(batch.id):
        custom_id = decode[item.custom_id]
        if item.result.type == "succeeded":
            data, cost, error = parse_message(item.result.message, models[custom_id], batch=True)
            results[custom_id] = JudgeResult(custom_id, data, cost, error)
        else:
            results[custom_id] = JudgeResult(custom_id, None, 0.0, f"judge_{item.result.type}")
    return results


# --- turning judgements into scores ------------------------------------------------------------

_WEIGHT = {"yes": 1.0, "partial": 0.5, "no": 0.0}


def groundedness(data: dict[str, Any] | None) -> float | None:
    """Share of claims the passages support (partial = half). None if there are no claims."""
    claims = (data or {}).get("claims") or []
    if not claims:
        return None
    return round(sum(_WEIGHT.get(c.get("supported"), 0.0) for c in claims) / len(claims), 4)


def citation_precision(data: dict[str, Any] | None) -> float | None:
    """Share of citations whose quoted text supports the sentence they are attached to."""
    cites = (data or {}).get("citations") or []
    if not cites:
        return None
    return round(sum(_WEIGHT.get(c.get("supports"), 0.0) for c in cites) / len(cites), 4)


def unsupported_claims(data: dict[str, Any] | None) -> list[str]:
    return [c["claim"] for c in (data or {}).get("claims") or [] if c.get("supported") == "no"]


# --- agreement with hand labels ----------------------------------------------------------------


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Chance-corrected agreement between two raters over the same items."""
    if not a or len(a) != len(b):
        raise ValueError("need two label lists of the same non-zero length")
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if expected == 1 else round((observed - expected) / (1 - expected), 4)


def agreement(run: dict[str, Any], labels: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Judge verdicts vs hand labels (`{"id": ..., "verdict": ...}` lines) on shared ids."""
    judged = {r["id"]: r["verdict"] for r in run["results"] if r.get("verdict")}
    pairs = [(judged[x["id"]], x["verdict"]) for x in labels if x["id"] in judged]
    if not pairs:
        raise ValueError("no labelled question was judged in this run")
    judge, human = [p[0] for p in pairs], [p[1] for p in pairs]
    disagreements = [
        x["id"] for x in labels if x["id"] in judged and judged[x["id"]] != x["verdict"]
    ]
    return {
        "items": len(pairs),
        "exact_agreement": round(sum(j == h for j, h in pairs) / len(pairs), 4),
        "cohen_kappa": cohen_kappa(judge, human),
        # Collapsing to pass/fail shows whether disagreements matter for the headline number.
        "pass_fail_agreement": round(
            sum((j == "correct") == (h == "correct") for j, h in pairs) / len(pairs), 4
        ),
        "disagreements": disagreements,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Judge agreement with hand labels")
    sub = parser.add_subparsers(dest="command", required=True)
    agree = sub.add_parser("agreement")
    agree.add_argument("--run", type=Path, required=True, help="answers report JSON")
    agree.add_argument("--labels", type=Path, required=True, help="JSONL of {id, verdict}")
    agree.add_argument("--out", type=Path, help="default: <run>-agreement.json")
    args = parser.parse_args(argv)

    run = json.loads(args.run.read_text(encoding="utf-8"))
    labels = [
        json.loads(line)
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bad = [x for x in labels if x.get("verdict") not in VERDICTS]
    if bad:
        print(f"Labels need a verdict in {VERDICTS}; check ids {[x.get('id') for x in bad]}")
        return 1
    result = {"run": args.run.name, "labels": args.labels.name, **agreement(run, labels)}
    out = args.out or args.run.with_name(args.run.stem + "-agreement.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
