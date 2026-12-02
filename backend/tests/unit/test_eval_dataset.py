"""The labelled dataset: validation catches wrong page references and access mistakes, and the
dev/test split is stable and frozen."""

from dataclasses import replace

from app.evaluation.dataset import (
    Corpus,
    Gold,
    LabelledQuestion,
    evidence_on_page,
    frozen_digest,
    split_of,
    validate,
)

CORPUS = Corpus(
    access={"policy.pdf": "organisation", "payroll.pdf": "finance"},
    titles={"policy.pdf": "Policy", "payroll.pdf": "Payroll"},
    pages={
        "policy.pdf": ["Cover page", "Hotels in Paris are capped at\nEUR 200 per night.", "Other"],
        "payroll.pdf": ["The supplemental wage rate is 22 percent for most payments."],
    },
)

GOOD = LabelledQuestion(
    id="q1",
    question="What is the hotel limit in Paris?",
    type="numeric",
    user="staff",
    answer="EUR 200 per night.",
    gold=(Gold("policy.pdf", 2, "capped at EUR 200 per night"),),
)


def errors_for(**changes: object) -> list[str]:
    return validate([replace(GOOD, **changes)], CORPUS)  # type: ignore[arg-type]


def test_a_correct_question_passes() -> None:
    assert validate([GOOD], CORPUS) == []


def test_evidence_must_be_on_the_stated_page() -> None:
    assert any(
        "not found on policy.pdf page 3" in e
        for e in errors_for(gold=(Gold("policy.pdf", 3, "capped at EUR 200 per night"),))
    )
    assert errors_for(gold=(Gold("policy.pdf", 9, "capped at EUR 200 per night"),))


def test_evidence_matching_ignores_case_whitespace_and_curly_quotes() -> None:
    curly = chr(0x2019)  # right single quotation mark, as PDFs often have
    corpus = Corpus(
        {"a.pdf": "organisation"}, {}, {"a.pdf": [f"The user{curly}s   password\nmust rotate"]}
    )
    assert evidence_on_page(corpus, Gold("a.pdf", 1, "the USER'S password must rotate"))


def test_access_rules_are_checked() -> None:
    finance_gold = (Gold("payroll.pdf", 1, "supplemental wage rate is 22 percent"),)
    assert any("cannot read" in e for e in errors_for(gold=finance_gold))
    assert errors_for(gold=finance_gold, user="finance") == []


def test_type_rules() -> None:
    assert any("empty gold" in e for e in errors_for(type="unanswerable"))
    assert any("two pages" in e for e in errors_for(type="multi-hop"))
    assert any("without a reference answer" in e for e in errors_for(answer=""))
    assert any("unknown type" in e for e in errors_for(type="trivia"))


def test_permission_restricted_needs_a_document_the_asker_cannot_read() -> None:
    hidden = (Gold("payroll.pdf", 1, "supplemental wage rate is 22 percent"),)
    ok = errors_for(type="permission-restricted", gold=(), restricted_gold=hidden)
    assert ok == []
    visible = (Gold("policy.pdf", 2, "capped at EUR 200 per night"),)
    bad = errors_for(type="permission-restricted", gold=(), restricted_gold=visible)
    assert any("readable by staff" in e for e in bad)


def test_duplicate_ids_are_reported() -> None:
    assert any("duplicate id" in e for e in validate([GOOD, GOOD], CORPUS))


def test_split_is_stable_and_about_30_percent_test() -> None:
    assert split_of("abc-001") == split_of("abc-001")
    share = sum(split_of(f"q-{i}") == "test" for i in range(2000)) / 2000
    assert 0.25 < share < 0.35


def test_frozen_digest_changes_only_with_the_test_split() -> None:
    test_q = next(
        replace(GOOD, id=f"t{i}", split="test") for i in range(100) if split_of(f"t{i}") == "test"
    )
    dev_q = replace(GOOD, id="d", split="dev")
    digest = frozen_digest([test_q, dev_q])
    assert frozen_digest([test_q, replace(dev_q, question="changed")]) == digest
    assert frozen_digest([replace(test_q, answer="changed"), dev_q]) != digest
