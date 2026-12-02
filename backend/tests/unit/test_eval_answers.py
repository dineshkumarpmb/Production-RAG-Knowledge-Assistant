"""Answer evaluation: judgements are applied per question and aggregated correctly, failures
and leaks are reported."""

from app.evaluation.answers import (
    AnswerResult,
    AnswersReport,
    Asked,
    apply_judgements,
    render_markdown,
    summarise,
)
from app.evaluation.judges import JudgeResult


def result(**kw: object) -> AnswerResult:
    base: dict[str, object] = dict(
        id="q",
        type="single-fact",
        user="staff",
        split="dev",
        question="Q?",
        reference="R",
        answer="A",
        answerable=True,
        not_found=False,
        abstained=False,
    )
    return AnswerResult(**(base | kw))  # type: ignore[arg-type]


def test_judgements_set_verdicts_scores_and_costs() -> None:
    asked = [
        Asked(result(id="q1"), [], [], []),
        Asked(result(id="q2", answerable=False), [], [], []),
    ]
    apply_judgements(
        asked,
        {
            "q1:correctness": JudgeResult(
                "q1:correctness", {"verdict": "correct", "missing": "", "reason": "ok"}, 0.01
            ),
            "q1:grounding": JudgeResult(
                "q1:grounding",
                {"claims": [{"claim": "x", "supported": "no"}], "citations": []},
                0.02,
            ),
            "q2:correctness": JudgeResult("q2:correctness", None, 0.0, "judge_refused"),
        },
    )
    first, second = asked[0].result, asked[1].result
    assert (first.verdict, first.groundedness, first.unsupported_claims) == ("correct", 0.0, ["x"])
    assert first.judge_cost_usd == 0.03
    assert second.verdict is None and second.judge_errors == ["judge_refused"]


def test_summary_metrics() -> None:
    rows = [
        result(
            id="1",
            verdict="correct",
            groundedness=1.0,
            gold_page_cited=True,
            context_recall=True,
            first_token_ms=500,
            total_ms=1000,
            cost_usd=0.01,
        ),
        result(
            id="2",
            verdict="partially_correct",
            groundedness=0.5,
            gold_page_cited=False,
            context_recall=True,
            first_token_ms=700,
            total_ms=1400,
            cost_usd=0.03,
        ),
        result(id="3", verdict="abstained", abstained=True, context_recall=False, cost_usd=0.0),
        result(id="4", type="unanswerable", answerable=False, abstained=True, verdict="abstained"),
        result(
            id="5",
            type="permission-restricted",
            answerable=False,
            abstained=False,
            leaks=["payroll.pdf"],
        ),
    ]
    s = summarise(rows)
    assert s["answerable"] == 3 and s["unanswerable_or_restricted"] == 2
    assert s["correct"] == round(1 / 3, 4)
    assert s["correctness_score"] == 0.5  # (1 + 0.5) / 3
    assert s["false_refusals"] == round(1 / 3, 4)
    assert s["abstention_accuracy"] == 0.5
    assert s["groundedness"] == 0.75
    assert s["gold_page_cited"] == 0.5  # abstained answers excluded
    assert s["context_recall"] == round(2 / 3, 4)
    assert s["leaks"] == 1
    assert s["cost_total_usd"] == 0.04


def test_markdown_lists_failures_and_leaks() -> None:
    rows = [
        result(id="ok", verdict="correct"),
        result(id="bad", verdict="incorrect", judge_reason="wrong number", context_recall=False),
        result(
            id="leak",
            type="permission-restricted",
            answerable=False,
            abstained=True,
            leaks=["payroll.pdf"],
        ),
    ]
    report = AnswersReport("qa.jsonl", "dev", "now", None, {}, summarise(rows), {}, rows)
    md = render_markdown(report)
    assert "**Permission leaks** (must be 0) | **1**" in md
    assert "**bad**" in md and "gold page NOT retrieved" in md and "wrong number" in md
    assert "LEAK: payroll.pdf" in md
    assert "**ok**" not in md
