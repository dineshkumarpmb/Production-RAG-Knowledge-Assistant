"""LLM judges: request shape, response parsing and cost, scores, agreement statistics."""

import json
from types import SimpleNamespace

import anthropic
import pytest

from app.evaluation import judges

CONFIG = judges.JudgeConfig()


def message(payload: object, stop_reason: str = "end_turn") -> SimpleNamespace:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=200,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            iterations=None,
        ),
    )


def test_requests_use_structured_output_and_a_cached_rubric() -> None:
    request = judges.correctness_request(CONFIG, "q7", "Q?", "ref", "answer")
    assert request.custom_id == "q7:correctness"
    params = request.params
    assert params["model"] == "claude-sonnet-5-5"
    assert params["output_config"]["format"]["schema"] is judges.CORRECTNESS_SCHEMA
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "<reference_answer>\nref" in params["messages"][0]["content"]
    assert "temperature" not in params  # rejected by current models


def test_citations_are_marked_in_the_answer() -> None:
    text = "Hotels cost 200. Taxis are free."
    marked = judges.mark_citations(text, [{"start": 0, "end": 16, "citations": [0, 2]}])
    assert marked == "<cite 0,2>Hotels cost 200.</cite 0,2> Taxis are free."


def test_grounding_request_lists_passages_and_quotes() -> None:
    request = judges.grounding_request(CONFIG, "q1", "A.", [], ["quote one"], ["passage text"])
    content = request.params["messages"][0]["content"]
    assert '<passage n="1">\npassage text' in content and "[0] quote one" in content


def test_parse_message_prices_tokens_and_halves_batch_cost() -> None:
    data, cost, error = judges.parse_message(message({"verdict": "correct"}), "claude-sonnet-5-5")
    assert data == {"verdict": "correct"} and error is None
    assert cost == pytest.approx((1000 * 2 + 200 * 10) / 1e6)
    _, batch_cost, _ = judges.parse_message(message({}), "claude-sonnet-5-5", batch=True)
    assert batch_cost == pytest.approx(cost / 2)


@pytest.mark.parametrize(
    ("payload", "stop", "expected"),
    [
        ("{}", "refusal", "judge_refused"),
        ("{", "max_tokens", "judge_truncated"),
        ("nope", "end_turn", "judge_bad_json"),
    ],
)
def test_parse_message_failures(payload: str, stop: str, expected: str) -> None:
    assert judges.parse_message(message(payload, stop), "claude-sonnet-5-5")[2] == expected


def test_scores() -> None:
    data = {
        "claims": [
            {"claim": "a", "supported": "yes"},
            {"claim": "b", "supported": "partial"},
            {"claim": "c", "supported": "no"},
            {"claim": "d", "supported": "yes"},
        ],
        "citations": [{"n": 0, "supports": "yes"}, {"n": 1, "supports": "no"}],
    }
    assert judges.groundedness(data) == 0.625
    assert judges.citation_precision(data) == 0.5
    assert judges.unsupported_claims(data) == ["c"]
    assert judges.groundedness({"claims": [], "citations": []}) is None


def test_cohen_kappa() -> None:
    assert judges.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # 3 of 4 agree; both raters 50/50 -> expected 0.5 -> kappa 0.5
    assert judges.cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "a"]) == 0.5
    with pytest.raises(ValueError):
        judges.cohen_kappa(["a"], [])


def test_agreement_with_hand_labels() -> None:
    run = {
        "results": [
            {"id": "1", "verdict": "correct"},
            {"id": "2", "verdict": "incorrect"},
            {"id": "3", "verdict": "partially_correct"},
            {"id": "4", "verdict": None},
        ]
    }
    labels = [
        {"id": "1", "verdict": "correct"},
        {"id": "2", "verdict": "correct"},
        {"id": "3", "verdict": "partially_correct"},
        {"id": "9", "verdict": "correct"},
    ]
    result = judges.agreement(run, labels)
    assert result["items"] == 3
    assert result["exact_agreement"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["disagreements"] == ["2"]


class FakeMessages:
    def __init__(self) -> None:
        self.calls = 0

    async def create(self, **params: object) -> SimpleNamespace:
        self.calls += 1
        if "boom" in str(params["messages"]):
            raise anthropic.APIConnectionError(request=None)  # type: ignore[arg-type]
        return message({"verdict": "correct", "missing": "", "reason": "ok"})


async def test_run_live_keys_results_by_custom_id_and_reports_errors() -> None:
    client = SimpleNamespace(messages=FakeMessages())
    requests = [
        judges.correctness_request(CONFIG, "a", "Q", "ref", "fine"),
        judges.correctness_request(CONFIG, "b", "Q", "ref", "boom"),
    ]
    results = await judges.run_live(client, requests, concurrency=2)  # type: ignore[arg-type]
    assert results["a:correctness"].data == {"verdict": "correct", "missing": "", "reason": "ok"}
    assert results["b:correctness"].error == "judge_connection"
