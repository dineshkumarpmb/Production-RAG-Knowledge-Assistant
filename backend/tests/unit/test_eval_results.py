"""The results report picks the right runs, computes intervals and says what isn't measured."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

from app.evaluation import results
from app.evaluation.answers import AnswerResult, AnswersReport, summarise

SAMPLE = results.REPORTS / "20261028-155647-nogit-retrieval.json"


def retrieval_report(dataset: str, recall5: float, leaks: int = 0) -> dict[str, object]:
    summary = {
        "config": "hybrid+rerank",
        "questions": 136,
        "metrics": {"recall@1": 0.7, "recall@5": recall5, "mrr": 0.8, "ndcg@10": 0.82},
        "by_type": {},
        "latency_p50_ms": 120.0,
        "latency_p95_ms": 480.0,
        "degraded_queries": 0,
        "rerank_p50_ms": 60.0,
        "rerank_p95_ms": 150.0,
        "leaks": leaks,
        "leak_checked": 150,
    }
    return {
        "dataset": dataset,
        "created_at": "2026-12-01T10:00:00+00:00",
        "git_sha": "abc1234",
        "config": {"candidates": 50, "ks": [1, 5, 10, 20]},
        "answerable": 136,
        "unanswerable": 14,
        "summaries": [summary],
    }


def answer(i: int, *, answerable: bool, verdict: str | None, abstained: bool) -> AnswerResult:
    return AnswerResult(
        id=f"q{i}",
        type="numeric" if answerable else "unanswerable",
        user="staff",
        split="test",
        question="?",
        reference="!",
        answer="...",
        answerable=answerable,
        not_found=abstained,
        abstained=abstained,
        verdict=verdict,
        groundedness=1.0 if answerable else None,
        citation_precision=0.9 if answerable else None,
        gold_page_cited=answerable and not abstained,
        context_recall=answerable,
        first_token_ms=1200.0 + i,
        total_ms=4000.0 + i,
        cost_usd=0.012,
        llm_cost_usd=0.012,
    )


def write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_wilson_interval() -> None:
    assert results.wilson(0, 0) is None
    low, high = results.wilson(45, 50) or (0, 0)
    assert 0.78 < low < 0.79 and 0.95 < high < 0.96  # 90 %, n=50
    assert results.wilson(10, 10) == (pytest.approx(0.722, abs=1e-3), 1.0)


def test_nothing_measured_says_so(tmp_path: Path) -> None:
    doc, block = results.build(tmp_path)
    assert doc.count("Not measured yet") == 5
    assert "Not measured yet." in block


def test_prefers_the_evaluation_test_split_and_reports_intervals(tmp_path: Path) -> None:
    shutil.copy(SAMPLE, tmp_path / SAMPLE.name)
    write(
        tmp_path / "20261201-100000-abc1234-retrieval.json",
        retrieval_report("qa.jsonl (dev)", 0.80),
    )
    write(
        tmp_path / "20261130-100000-abc1234-retrieval.json",
        retrieval_report("qa.jsonl (test)", 0.88),
    )
    write(
        tmp_path / "20261201-110000-abc1234-retrieval-rrf30.json",
        retrieval_report("qa.jsonl (dev)", 0.81),
    )

    answers = [answer(i, answerable=True, verdict="correct", abstained=False) for i in range(45)]
    answers += [
        answer(45 + i, answerable=True, verdict="incorrect", abstained=False) for i in range(5)
    ]
    answers += [
        answer(50 + i, answerable=False, verdict="abstained", abstained=True) for i in range(10)
    ]
    report = AnswersReport(
        dataset="qa.jsonl",
        split="test",
        created_at="2026-12-02T09:00:00+00:00",
        git_sha="abc1234",
        config={
            "model": "claude-opus-5-5",
            "effort": "medium",
            "judge_model": "claude-sonnet-5-5",
            "top_k": 8,
        },
        summary=summarise(answers),
        by_type={},
        results=answers,
    )
    run = tmp_path / "20261202-090000-abc1234-answers-test.json"
    write(run, asdict(report))
    write(
        tmp_path / "20261202-090000-abc1234-answers-test-agreement.json",
        {
            "run": run.name,
            "labels": "labels.jsonl",
            "items": 50,
            "exact_agreement": 0.9,
            "cohen_kappa": 0.78,
            "pass_fail_agreement": 0.94,
            "disagreements": ["q3"],
        },
    )

    doc, block = results.build(tmp_path)

    # The test split of the evaluation set wins over a newer dev run and over the sample.
    assert "`eval/reports/20261130-100000-abc1234-retrieval.json`" in doc and "split `test`" in doc
    assert "4-document sample" not in doc
    assert "| Hybrid + rerank | 0.700 | 0.880 |" in doc
    assert "| `rrf30` | dev | 0.810 |" in doc  # ablations: labelled runs
    assert "Correct (judge) | 90.0% (79%" in doc  # 45 of 50, with its interval
    assert "Abstention on unanswerable / restricted | 100.0% (72%" in doc
    assert "**0 of 60**" in doc  # leaks
    assert "| 50 | 90.0% | 0.78 | 94.0% |" in doc  # judge agreement
    assert "| Correct answers (judge) | 90.0% (79%" in block
    assert "Not measured yet" in doc  # the load test still is


def test_check_mode_detects_stale_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n\n{results.START}\nold\n{results.END}\n", encoding="utf-8")
    monkeypatch.setattr(results, "README", readme)
    monkeypatch.setattr(results, "RESULTS", tmp_path / "results.md")
    empty = tmp_path / "reports"
    empty.mkdir()
    assert results.main(["--reports", str(empty), "--check"]) == 1
    assert results.main(["--reports", str(empty)]) == 0
    assert results.main(["--reports", str(empty), "--check"]) == 0
    assert readme.read_text(encoding="utf-8").startswith("# x\n\n<!-- results:start -->")


def test_committed_results_match_the_reports() -> None:
    """docs/results.md and the README block are regenerated whenever a report is added."""
    assert results.main(["--check"]) == 0, "run: python -m app.evaluation.results"
