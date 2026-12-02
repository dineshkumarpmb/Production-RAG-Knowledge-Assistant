# Dataset review

`qa.jsonl` was drafted by Claude from the extracted page text and machine-checked: every evidence quote is on its stated page, ids are unique, type rules hold, and every access rule is respected. It has **not yet been reviewed by a person**. The plan calls for a review before the numbers are published.

## How to review

For each question (or at least the 61 in the test split, then a sample of dev):

1. **Is it a question a real employee would ask?** Natural wording, self-contained.
2. **Is the reference answer right and complete?** Open the page (`python -m app.evaluation.dataset pages --out /tmp/pages`, or the PDF itself) and check the specifics: numbers, conditions, exceptions.
3. **Is the gold complete?** If the same fact is stated on another page, add that page (with an evidence quote), or a correct answer citing it will be scored as a miss.
4. **Unanswerable / permission-restricted:** is the answer really absent from every document the asker can read?
5. **Type:** does a `paraphrase` really avoid the document's wording? Does an `exact-term` hinge on an identifier?

Edit `qa.jsonl`, run `python -m app.evaluation.dataset validate`. If you changed any test question, the validator reports that the frozen split changed; run `python -m app.evaluation.dataset freeze` and note the change in the commit message.

## Flagged during drafting

| Id | Concern |
|---|---|
| gsa-024 | The two 18F documents disagree (WCAG 2.1 AA vs 2.2 AA); the reference answer reports both. Keep only if testing conflicting sources is wanted. |
| gsa-026 | The answer is a calculation (~$1.96M a year × 3 ≈ $5.9M, under $10M), not a quoted figure. |
| gsa-021 | Combines a 1–3 year rule for time-and-materials contracts (buying guide p3) with "usually three years" (field guide p13, which doesn't name the contract type). |
| gsa-028, gsa-030 | Unanswerable, but the documents touch the topic (pay questions go to a team; acknowledging incidents without a deadline). |
| nid-012, nid-018 | Paraphrases that still share a key word with the evidence ("Social Security number", "children"). |
| nid-022 | The two volumes differ in strength (SHOULD vs SHALL for IAPAR < 0.07); the answer states both. |
| nid-028 | Multi-hop "does 800-171r3 03.05.07 conflict with 800-63B": the answer says "in emphasis"; a simpler wording may grade more reliably. |
| nid-033 | A 30-day rule for *confirmation* codes in 63A p37 resembles the asked-about *recovery* codes rule (63B p59); a system citing 63A would be marked wrong. |
| nid-009, nid-026 | Gold is the top of 800-63B p20; check that chunking doesn't put the sentence with p19. |
| nsec-006 | The answer lists all conditions for public disclosure; the evidence quotes only the first (the rest are on the same page). |
| nsec-022 | The SSDF table text is interleaved by extraction on p18. |
| nsec-039 | Compares an *example* learning goal (48 hours, 800-50r1) with the BOD 22-01 deadline cited in 800-40r4. |
| nsec-034 | Close to trivia ("over 20,000 vulnerabilities in 2021"). |
| nsec-038, nsec-040 | Unanswerable, next to text that says "per organisation policy" without a number. |
| irs-008, irs-012, irs-018, irs-041 | The answer includes details on the gold page beyond the quoted evidence; confirm they are right. |
| irs-019 | The earned-income limits in the answer may also appear on other p596 pages not listed as gold. |
| irs-037, irs-039 | Read from flattened tables (EIC table: MFJ, 2 children, $38,000–38,050 → $5,561; Simplified Method Table 1: age 61–65 → 260). Confirm the column reading. |
| irs-042 | Unanswerable (quarterly underpayment interest rate); confirm no publication states it in other words. |
| biz-007 | p334 p41 added as second gold; only p587 p3 lists all the tests. |
| biz-008 | Depends on the one-year realistic-expectation rule (p463 p5); a similar rule on p18 is not gold. |
| biz-012 | p3 p3 limits Form 8822-B to address changes; included as second gold anyway. |
| biz-022 | Fixed during merge: the rule repeats in the adoption section (pp. 68, 78), now listed. |
| biz-028 | Pub 525 (readable by finance) gives the 2025 parking limit ($325), the question asks 2026 ($340, p15b). |
| biz-036 | p15b p30 also gives $1.50 (unsafe-conditions rule); restricted_gold lists p27 only. |
| biz-032 / biz-040 | The same sick-pay fact asked by finance (answerable) and by staff (restricted): a deliberate pair. |
