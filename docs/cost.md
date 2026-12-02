# Cost

What a question costs, where the money goes, and what changes it. These are **estimates** from typical token counts and the prices in `backend/app/generation/pricing.py` (USD per million tokens). Measured costs come from each question's actual usage. They appear in **Admin → Usage**, in the answer evaluation, and in [results](results.md) once measured; prefer those to the estimates below.

## Per question

| Part | Model | Typical tokens | Estimated cost |
|---|---|---|---:|
| **Answer** | `claude-opus-5-5`, medium effort ($4 in / $20 out) | about 4,000 in (system prompt, up to 3,000 of passages, question, recent turns) and about 600 out (answer and thinking) | **$0.028** |
| Follow-up rewriting (not on a first question) | `claude-haiku-5-5` ($0.10 / $0.50) | about 600 in, 40 out | $0.00008 |
| Conversation summary (every ~10 messages) | `claude-haiku-5-5` | about 3,000 in, 300 out | $0.0005, occasionally |
| Query embedding | local bge-m3, or Voyage `voyage-4` ($0.06) | about 15 | $0, or $0.000001 |
| Reranking 30 candidates | local cross-encoder, or Voyage `rerank-2.5` ($0.05) | about 16,500 | $0, or $0.0008 |
| "Not found" answers | none: Claude is not called | 0 | **$0** |

So a question costs about **3 cents**, almost all of it the answer model's input and output. Output tokens (including thinking) cost five times input tokens, so long answers and high effort raise the cost most.

**The system prompt is cached.** The fixed instructions (about 640 tokens) carry `cache_control`. Within five minutes of the last question, they are read at $0.20 per million instead of $4, saving about $0.0024 per question. The first question after a pause pays 1.25 times to write the cache. Admin → Usage shows the measured share of input tokens read from the cache.

## By answer model

The same ~4,000 in / 600 out per answer:

| Model | Per question | Per 1,000 questions | Notes |
|---|---:|---:|---|
| `claude-opus-5-5` (default) | $0.028 | $28 | |
| `claude-sonnet-5-5` | $0.014 | $14 | Half the cost; an ablation in the answer evaluation measures what it gives up |
| `claude-haiku-5-5` | $0.0007 | $0.70 | 40× cheaper; expect weaker multi-hop answers |

Change it with `LLM_MODEL` and `LLM_EFFORT`. `python -m app.evaluation.answers --model ... --effort ...` measures quality and cost side by side before switching.

## Ingestion (once per document)

| | Local (bge-m3) | Voyage `voyage-4` |
|---|---:|---:|
| 68-document evaluation corpus (2,552 PDF pages, ~1.7 M tokens with headers and overlap) | $0 (about an hour on CPU) | about $0.10 |

Embeddings are cached by text hash and model, so reprocessing or re-uploading unchanged text costs nothing. Admin → Ingestion shows the measured tokens and cost.

## Evaluation runs

| Run | Estimate |
|---|---:|
| Answer evaluation, 61 test questions, judged through the Batches API (half price) | about $2.60 ($1.70 answers + $0.85 judging) |
| Same, all 197 questions | about $8 |
| Retrieval evaluation | $0 with local models |

Each run prints its estimate and asks before spending anything.

## Controls

- **Daily budget per organisation:** `DAILY_BUDGET_USD`. The alarm goes to the log, the audit log, a metric and a banner on the Usage page; `BUDGET_ACTION=block` refuses questions until the next UTC day ([performance](performance.md#cost-accounting)).
- **Free paths:** no model call when nothing relevant is found; the query-embedding cache; the ingestion embedding cache.
- **Bounded input:** the context budget (`CONTEXT_TOKEN_BUDGET=3000`), history limits (`CHAT_HISTORY_MESSAGES`, `CHAT_HISTORY_MAX_CHARS`) and older turns folded into a short summary.
- **Spend alert across the system:** the Prometheus `DailySpendHigh` rule (above $50 in 24 hours by default).
