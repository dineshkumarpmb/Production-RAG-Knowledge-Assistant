# Evaluation methodology

How the assistant's quality is measured, and why it is measured that way. The commands, file formats and metric definitions are in [eval/README.md](../eval/README.md). The numbers are in [results](results.md), generated from the run reports.

## What the evaluation must show

The plan's success criteria ([PLAN.md](../PLAN.md) §6), each with how it is measured:

| Question | Measured by |
|---|---|
| Does retrieval find the right pages? | Recall@1/5/10/20, MRR and nDCG@10 per configuration (keyword, vector, hybrid, hybrid + rerank) |
| Are answers correct and grounded? | Correctness against a reference answer; groundedness of each claim in the passages given to the model |
| Are citations right? | Citation precision (the quoted text supports its sentence), citation recall (a gold page is cited), page accuracy |
| Does it refuse when it should, and only then? | Abstention on unanswerable and permission-restricted questions; false refusals on answerable ones |
| Does anything leak across permissions? | Every search and citation checked against the asker's access. **Must be 0** |
| How fast and how expensive? | Time to first token and to a complete answer (p50, p95), per-stage retrieval latency, and cost per question split by component |
| Can the automatic judge be trusted? | Agreement with human labels: exact agreement and Cohen's kappa |

## The test set

- **A realistic, licence-clean corpus.** 68 public-domain US government documents: NIST security guidance, IRS publications, an OPM handbook and 18F guides. That is 2,552 PDF pages plus Markdown, DOCX and plain text, so every parser is exercised. Long, dense, cross-referencing documents are what a company's policies and manuals look like. Checksums are pinned, so a re-published PDF can't silently move a gold page.
- **Access rules are part of the corpus.** Four employer-tax publications are readable only by a Finance group. Questions are asked as a staff member or a Finance member, through the same access rules as the app.
- **197 questions in seven types:**
  - single fact, paraphrase (worded unlike the document), exact term (identifiers such as `PR.AA-01`), numeric, multi-hop (two or more pages, often across documents);
  - unanswerable (on topic, but in no document);
  - permission-restricted (the answer exists only in Finance documents, asked by someone outside Finance).
- **Gold pages are verified, not trusted.** Each gold reference has an `evidence` quote, which must appear on that page of the text the app itself extracts, with the same parser and clean-up. A wrong page number fails validation. Where a fact appears on several pages, all of them are gold, so a correct answer citing another occurrence isn't scored as wrong.
- **Frozen test split.** About 30% of questions, chosen by a hash of the question ID, form the test split, and a checksum freezes it. Settings are tuned on the 136 dev questions; reported numbers come from the 61 test questions. Changing the test split fails validation until it is deliberately re-frozen.

**How the questions were made:** Claude drafted them from the extracted page text, in five document groups, and the validator checked every one. **A human review is still pending** ([REVIEW.md](../eval/datasets/REVIEW.md) lists about 30 questions flagged while drafting). Until then, treat the results as provisional: an LLM-written question can be easier for an LLM to answer, and its reference answer can be wrong.

## Retrieval metrics

Relevance is judged at page level, because pages are what users cite and open. A retrieved chunk counts when its page range covers a gold page (and its heading, if one is given). A page found twice counts once. nDCG uses binary gains.

Latency is measured per stage (keyword, query embedding, vector, fusion, hydration, rerank), because the slow stage depends on the hardware. On a small CPU-only machine it is query embedding; on others it is reranking.

## Answer metrics and the judge

- **Correctness:** a judge compares the answer with the reference answer and returns `correct`, `partially_correct`, `incorrect` or `abstained`, with a reason. The headline score counts partial answers as half.
- **Groundedness:** the judge splits the answer into claims and checks each against the passages the model actually received (recorded during the run), not the whole corpus. This measures faithfulness, separately from correctness.
- **Citation precision:** the judge checks each citation's quoted text against the sentence it is attached to.
- **Computed, not judged:** citation recall, page accuracy, context recall (whether a gold page reached the model), citation coverage, leaks, latency and cost.
- **The judge is a different model** (`claude-sonnet-5-5`) from the answer model (`claude-opus-5-5`), with fixed rubric prompts and structured JSON output. Judging can go through the Batches API at half the price.
- **Trust in the judge is measured, not assumed.** Hand-label at least 50 answers, then `judges agreement` reports exact agreement, Cohen's kappa and pass/fail agreement, with the disagreeing IDs. A kappa below about 0.6 means the correctness numbers shouldn't be reported without human review.

## Reading the numbers

- **Intervals:** rates in [results](results.md) carry a 95% Wilson interval. With 61 test questions, one question moves a rate by 1.6 points, and the interval around 80% is roughly ±10 points. Differences smaller than that between two configurations are not evidence that either is better.
- **The 4-document sample** (Phase 3, and the CI smoke evaluation) checks that the pipeline works and that nothing regresses badly. It is far too small to rank configurations; the results page labels it as such when it is the only data.
- **Ablations change one setting at a time** and are run on the dev split with a label; `compare` lines up their reports. Settings that need re-ingestion (chunk size, contextual header, embedding model) are compared by reprocessing the corpus, running the evaluation, and reprocessing back.

## Threats to validity

| Threat | Mitigation | Remaining risk |
|---|---|---|
| LLM-written questions favour LLM answers | Evidence-verified gold, varied types, human review planned | Until reviewed, scores may be optimistic |
| Judge bias or leniency | A different judge model, rubric prompts, agreement with hand labels | Agreement is not yet measured |
| Overfitting settings to the test set | Tuning on dev only; frozen test split | One shared corpus: not a test of other domains |
| Gold incompleteness (a fact on an unlisted page) | Search for repeats during drafting; flagged cases in REVIEW.md | Some correct answers may be scored as misses |
| Hardware-dependent latency | Per-stage timings; note the machine and model providers next to any latency you report (reports don't record them) | Latencies from this 6 GB laptop are not representative |
| English-only, US-government style | Stated as a limitation | Multilingual evaluation is a stretch goal |

## Regression protection

- **CI smoke evaluation:** every PR runs retrieval on the 4-document sample with the real local models, and fails below minimum scores (`eval/baselines/retrieval-sample.json`) or on any leak.
- **Baseline check:** `retrieval --baseline <report> --max-drop 0.05` fails when any metric drops by more than 0.05.
- **Recorded runs:** each run's settings and headline metrics go to the `eval_runs` table, shown under **Admin → Evaluation**.
