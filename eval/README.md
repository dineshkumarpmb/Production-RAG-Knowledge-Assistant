# Evaluation

How well the assistant finds the right pages, answers correctly from them, cites them, refuses when the documents don't have the answer, and never shows a document to someone who can't read it. Every reported number comes from these tools: after a run, `python -m app.evaluation.results` regenerates [docs/results.md](../docs/results.md) and the README's results table. Why it is measured this way: [docs/evaluation.md](../docs/evaluation.md).

## What is here

| Path | What it is |
|---|---|
| `corpus/manifest.json` | The evaluation corpus: 68 public-domain US government documents (52 PDFs: NIST security and identity guidance, IRS publications, an OPM handbook; 16 18F guides converted to Markdown, DOCX and plain text). URL, licence, SHA-256 and access group per file. |
| `corpus/public/` | The downloaded files (not committed; `fetch_corpus` creates it). |
| `datasets/qa.jsonl` | **197 labelled questions** (136 dev, 61 test) with reference answers and gold pages. |
| `datasets/qa.test.sha256` | Checksum of the frozen test split. |
| `datasets/REVIEW.md` | Review checklist and the questions flagged for a human look. |
| `corpus/sample/`, `datasets/sample_qa.jsonl` | The 4-document smoke set from Phase 3. |
| `reports/` | Generated reports (Markdown + JSON), committed when they are results worth keeping. |

### The dataset

| Type | Dev | Test | What it tests |
|---|---:|---:|---|
| single-fact | 30 | 18 | A fact stated in one place |
| paraphrase | 28 | 10 | The same, asked in different words (hard for keyword search) |
| exact-term | 26 | 4 | Identifiers: form numbers, control IDs (`PR.AA-01`, `03.01.08`), defined terms |
| numeric | 21 | 13 | Limits, amounts, percentages, deadlines |
| multi-hop | 16 | 6 | Needs two or more pages, often across documents |
| unanswerable | 10 | 7 | On-topic, but the answer is in none of the documents |
| permission-restricted | 5 | 3 | The answer exists only in Finance documents; asked by someone outside Finance |

- **Access:** 4 IRS employer-tax publications (p15, p15a, p15b, p583) are shared only with a Finance group. Questions are asked as `staff` (organisation member) or `finance` (also in Finance), so the same access rules as in the app apply. 7 questions are asked by `finance` about those documents; 8 permission-restricted ones are asked by `staff` and must come back "not found" with **no** Finance document retrieved or cited.
- **Gold pages are checked, not trusted:** every gold reference carries an `evidence` quote that must appear on that page of the text the app extracts (same parser and clean-up as ingestion). `python -m app.evaluation.dataset validate` fails on any mismatch, so a wrong page number cannot slip in. When a fact appears on several pages, all of them are listed.
- **Splits:** `test` (~30 %, chosen by a hash of the question id) is frozen: tune on `dev`, report `test`. `validate` fails if the test split changes after `freeze`; re-freeze only for a deliberate fix and say so.
- **How it was made:** drafted by Claude from the extracted page text, five document groups in parallel, each question self-checked by the validator, then spot-checked. It has **not yet been reviewed by a person**; `datasets/REVIEW.md` lists what to check.

## Run it

Everything runs against the local stack (`docker compose up -d`), from `backend/`.

```bash
# 1. Corpus: download (checksums verified) and load into an "Evaluation" organisation
python -m app.evaluation.fetch_corpus
export RAG_PASSWORD='a-password-of-12+-chars'
python -m app.evaluation.load_corpus --manifest     # creates eval-admin/-staff/-finance@example.com, the Finance group, uploads, shares

# 2. Dataset checks (no services needed)
python -m app.evaluation.dataset validate

# 3. Retrieval: keyword vs vector vs hybrid vs hybrid+rerank (free: no LLM calls)
docker compose exec api python -m app.evaluation.retrieval --split dev

# 4. Answers end to end (needs ANTHROPIC_API_KEY; prints a cost estimate and asks first)
docker compose exec api python -m app.evaluation.answers --split dev --limit 10   # try a few
docker compose exec api python -m app.evaluation.answers --split test --batch     # the reported run
```

### Metrics

| Area | Metric | How |
|---|---|---|
| Retrieval | Recall@1/5/10/20, Hit@k, MRR, nDCG@10, p50/p95 latency | Gold page (and heading, if given) vs ranked chunks; a page found twice counts once |
| Answer correctness | correct / partially correct / incorrect / abstained; score = correct + ½ partial | LLM judge vs the reference answer |
| Groundedness | Share of the answer's claims supported by the passages given to the model | LLM judge (claim by claim) |
| Citation precision | Share of citations whose quoted text supports the sentence they're on | LLM judge |
| Citation coverage | Share of the answer text inside cited spans | Computed |
| Gold page cited / page accuracy | A citation points at a gold page / share of citations that do | Computed |
| Context recall | The passages given to the model include a gold page | Computed |
| Abstention | Unanswerable and restricted questions get "not found"; answerable ones don't (false refusals) | Judge, or the "not found" path |
| **Leaks** | Retrieved or cited chunks from a document the asker can't read. **Must be 0**; any leak fails the run (exit code 1) | Computed from the manifest's access groups |
| Latency | Time to first token, total: p50 / p95 | Measured |
| Cost | Per question (answer + query rewriting), mean and p95; judging reported separately | From `usage` and configured prices |

The judge is `claude-sonnet-5-5` by default, a different model from the answer model (`claude-opus-5-5`), so the generator doesn't grade itself. `--batch` sends the judge calls through the Message Batches API at half price (results usually within the hour). Each report ends with a **failure list** (question, expected and actual answer, judge reason, and whether the gold page was even retrieved), which is where the failure analysis starts.

### Judge reliability

Hand-label a sample (at least 50 questions) as `{"id": ..., "verdict": "correct|partially_correct|incorrect|abstained"}` lines, then:

```bash
python -m app.evaluation.judges agreement --run ../eval/reports/<answers run>.json --labels labels.jsonl
```

It reports exact agreement, Cohen's kappa and pass/fail agreement, and lists the disagreements.

### Ablations

Each run's report records its configuration; `compare` puts reports side by side and shows only the settings that differ.

| Ablation | How |
|---|---|
| Keyword / vector / hybrid / hybrid + rerank | One retrieval run reports all four |
| Fusion and search settings | `retrieval --rrf-k 30 --keyword-weight 0.5 --candidates 100 --ef-search 200 --label rrf30` |
| Context size (top-k) | `answers --top-k 3` / `5` / `8` |
| Generator model and effort | `answers --model claude-sonnet-5-5 --effort low` (and so on) |
| Reranker local vs hosted | Restart with `RERANKER_PROVIDER=voyage`, rerun |
| Chunk size, contextual header, embedding model | Change `CHUNK_TARGET_TOKENS` / `CHUNK_CONTEXTUAL_HEADER` / `EMBEDDING_MODEL`, restart the worker, reprocess the corpus (`celery ... ingestion.reembed_stale` for the model), rerun with `--label` |

```bash
python -m app.evaluation.compare ../eval/reports/*-retrieval-*.json
```

### Regression check (smoke eval)

```bash
# Save a baseline once, then fail (exit 1) if any metric drops by more than 0.05, or anything leaks
python -m app.evaluation.retrieval --split dev --save-baseline ../eval/baselines/retrieval-dev.json
python -m app.evaluation.retrieval --split dev --baseline ../eval/baselines/retrieval-dev.json --max-drop 0.05
```

`--ids-file` limits a run to listed question ids (a quick smoke set). Wiring this into CI is part of Phase 11: it needs Postgres and the embedding model in the CI job.

### Where results go

- `eval/reports/<time>-<git sha>-retrieval[-label].md/.json` and `...-answers-<split>.md/.json`
- A row in the `eval_runs` table (configuration and headline metrics), shown to admins of the Evaluation organisation under **Admin → Evaluation** in the web app (`GET /admin/eval-runs`). `--no-db` skips it.
