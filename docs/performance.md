# Observability, performance and cost

How to see what the assistant is doing (traces, metrics, dashboard), what it costs (per question, per person, per day, against a budget), what was changed for speed, and how to load-test it.

## At a glance

| What | Where | How to switch it on |
|---|---|---|
| Traces: one per request, a span per stage | Jaeger, http://localhost:16686 | `OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 docker compose --profile observability up -d` |
| Metrics: rates, stage latencies, tokens, cost, degradation | `GET /metrics`; Prometheus, http://localhost:9090 | On by default (`METRICS_ENABLED`); Prometheus comes with the `observability` profile |
| Dashboard | Grafana, http://localhost:3000, "RAG Knowledge Assistant" | `observability` profile (anonymous read-only; `admin`/`admin` to edit) |
| Alerts | Prometheus → Alerts (`deploy/observability/alerts.yml`) | `observability` profile |
| Spend per day, person and model; response times; budget | Web app: **Admin → Usage** (`GET /admin/usage`) | Always on |
| Daily budget alarm | Log, audit log, `rag_budget_alarms_total`, Admin → Usage banner | `DAILY_BUDGET_USD=5` (and `BUDGET_ACTION=block` to refuse questions) |
| Trace ID in every log line | API logs (`trace_id`, `span_id`) | Whenever tracing is on |

## Tracing

A question is one trace:

```
POST /chat/{conversation_id}/messages        HTTP span (status, route, request id)
├─ rewrite                                   follow-up -> standalone search query (Haiku), if any
├─ retrieve
│  └─ search                                 hits, candidates, reranked?, not found?, degraded
│     ├─ keyword          ┐ concurrently
│     ├─ embed_query      │ (skipped on a query-embedding cache hit)
│     ├─ vector           ┘
│     ├─ fuse                                reciprocal rank fusion
│     ├─ hydrate                             load chunk and document details
│     └─ rerank                              cross-encoder
└─ generate                                  model, tokens (incl. cached), cost, stop reason, first-token ms
```

- An incoming W3C `traceparent` header is honoured, so a caller's trace (for example the frontend or a gateway) continues into the API.
- `OTEL_SAMPLE_RATIO` (default 1.0) keeps a share of traces; sampling follows the parent's decision.
- Without `OTEL_EXPORTER_OTLP_ENDPOINT` no exporter is installed and spans cost almost nothing.
- Every log line written inside a request carries `trace_id`, so a log line leads to its trace and back. The request ID (`X-Request-ID`) is also on the HTTP span.
- Not traced yet: the ingestion worker (Celery). Its timings are in each document's metadata and the ingestion report.

## Metrics

Served at `GET /metrics` in the Prometheus format. Labels are route templates (`/documents/{document_id}`), never raw paths, so the number of series stays small.

| Metric | Labels | Meaning |
|---|---|---|
| `rag_http_requests_total` | method, route, status | Requests handled |
| `rag_http_request_duration_seconds` | method, route | Request time; for chat, until the streamed answer ends |
| `rag_retrieval_stage_duration_seconds` | stage | keyword, embed_query, vector, fuse, hydrate, rerank, total (search and chat) |
| `rag_answer_stage_duration_seconds` | stage | rewrite, retrieval, first_token, generation, total |
| `rag_answers_total` | outcome | answered, not_found, error, cancelled |
| `rag_llm_tokens_total` | model, kind | input, output, cache_read, cache_write |
| `rag_cost_usd_total` | component | answer, helper (rewriting and summaries), rerank (hosted) |
| `rag_degraded_total` | reason | vector_unavailable, rerank_unavailable, rewrite_unavailable |
| `rag_query_embedding_cache_total` | result | hit, miss |
| `rag_budget_alarms_total` | action | alert, block |

**Access:** with `METRICS_TOKEN` set, `/metrics` needs `Authorization: Bearer <token>` (add `authorization: { credentials: ... }` to `deploy/observability/prometheus.yml`). With `ENV=prod` the endpoint is off unless a token is set.

**Alerts** (`deploy/observability/alerts.yml`, starting thresholds to tune with real numbers): server errors above 2 % for 5 min; p95 first token above 8 s; p95 retrieval above 1.5 s; repeated degraded answers; more than $50 of spend in 24 h; any budget alarm.

## Cost accounting

Every answer's cost is computed from the API's reported token usage and the configured prices (`app/generation/pricing.py`, overridable with `LLM_PRICES`): answer generation (with prompt-cache reads and writes priced separately), follow-up rewriting, conversation summaries, and hosted reranking (Voyage) when used. It is stored per question in the query log.

**Admin → Usage** (`GET /admin/usage?days=7|30|90`) shows, for the admin's own organisation:

- questions, total spend, mean and p95 cost per question, and today's spend against the budget;
- spend per day as a chart, with a table view;
- median and p95 response time per stage (complete answer, first text, search, rerank, rewriting, writing) from the query log; failed and abandoned answers are left out;
- spend and tokens per model, the share of input tokens served from the prompt cache, and spend per person.

**Budget:** `DAILY_BUDGET_USD` is a per-organisation limit per UTC day. The first question after the day's spend reaches it raises the alarm once per day: a `budget.exceeded` warning in the logs, an audit-log entry, `rag_budget_alarms_total`, and a banner on Admin → Usage. With `BUDGET_ACTION=alert` (default) questions are still answered; with `block` they are refused (HTTP 429, `budget_exceeded`) until the next UTC day. The check runs before each answer, so the answer that crosses the line still completes. Each concurrent request can overshoot by at most one answer.

Embedding cost at ingestion is reported separately (Admin → Ingestion); query embeddings with a hosted model cost a fraction of a cent per thousand questions and are not itemised.

## Performance work

| Change | Why | Status |
|---|---|---|
| Keyword and vector search run concurrently | The slower of the two, not their sum | Since Phase 3 |
| Sources are streamed before generation starts | The user sees what was found while Claude writes | Since Phase 5 |
| Prompt caching of the fixed system prompt | Cheaper and faster input on every answer; the cache share is on Admin → Usage | Since Phase 5 |
| **Query embedding cache** (`QUERY_EMBEDDING_CACHE_SIZE`, default 1,000 per API process) | A repeated question skips the embedding call, which sits on the critical path of every search (local bge-m3 on CPU: tens to hundreds of ms) | New. Exact text match per model; the hit rate is on the dashboard |
| **Database connection pool sized for hybrid search** (`DB_POOL_SIZE=10`, `DB_MAX_OVERFLOW=20`) | One hybrid search holds up to three connections at once (keyword, vector, hydrate) next to the request's own; SQLAlchemy's default (5 + 10) queues at about 4 concurrent searches | New |
| HNSW `ef_search` (`HNSW_EF_SEARCH`, default 100) | Recall against latency | To tune with a measured sweep (below) |

**Tuning `ef_search` by measurement:** the retrieval evaluation reports recall and p50/p95 search latency per configuration. Run it at a few values on the evaluation corpus and keep the lowest value whose recall is within noise of the best:

```bash
for ef in 40 100 200 400; do
  docker compose exec api python -m app.evaluation.retrieval --split dev --ef-search $ef --label ef$ef
done
python -m app.evaluation.compare ../eval/reports/*-retrieval-ef*.json
```

## Load testing

`backend/loadtest/locustfile.py` simulates employees. Each one mostly asks questions (a new conversation, sometimes a follow-up), sometimes runs a reranked search and occasionally browses the library, with 2–6 s between actions. Questions come from `eval/datasets/qa.jsonl`. Besides Locust's per-request numbers it reports, per answer, the time to the `sources` event, to the first answer text and to `done`. An answer that ends in an `error` event counts as a failure even though its HTTP status is 200. The run exits with code 1 if more than 1 % of requests fail.

The run uses `LLM_PROVIDER=simulated`: a stand-in for Claude that streams a cited extract of the top passage with Claude-like timing (`SIMULATED_FIRST_TOKEN_MS=800`, `SIMULATED_TOKENS_PER_SECOND=80`). Everything else is real: auth, Postgres, hybrid search, the local reranker, streaming, saving and logging. So it measures this system without spending on the API. Claude's own latency comes from a small run with the real model (or the answer evaluation's first-token numbers). The API refuses to start with the simulated provider when `ENV=prod`.

```bash
# 1. The stack with the simulated model; one shared test account, so raise the per-user limits
LLM_PROVIDER=simulated RATE_LIMIT_CHAT_PER_MINUTE=10000 RATE_LIMIT_SEARCH_PER_MINUTE=10000 \
OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 docker compose --profile observability up -d
python -m app.evaluation.load_corpus --manifest            # the evaluation corpus (once)

# 2. 20 concurrent users for 10 minutes
pip install -e ".[loadtest]"
export LOADTEST_EMAIL=eval-staff@example.com LOADTEST_PASSWORD="$RAG_PASSWORD"
locust -f loadtest/locustfile.py --host http://localhost:8000 --headless \
  --users 20 --spawn-rate 2 --run-time 10m --csv ../eval/reports/loadtest/run --html ../eval/reports/loadtest/run.html
python loadtest/summarise.py ../eval/reports/loadtest/run    # Markdown table for the report
```

Watch Grafana during the run. The stage panels show where time goes (rerank on CPU is the usual suspect), and Jaeger shows individual slow requests.

**Hardware note:** the full local stack (Postgres, Redis, bge-m3 and the cross-encoder in the `models` service, API, worker, plus Prometheus, Grafana and Jaeger) needs about 8 GB of free memory. The models service alone holds about 2.5 GB. On a smaller machine, run with `EMBEDDING_PROVIDER=voyage RERANKER_PROVIDER=voyage` (hosted models, no `models` memory) or on a larger host, and record which in the report: results on CPU-only local models are not comparable to hosted ones.

## Results

**Not yet measured.** The development laptop has 6 GB of RAM (under 1 GB free), less than the stack needs, so a load test there would measure swapping. What has been verified:

- Unit and integration tests for the spans (one trace per answer, continuing an incoming `traceparent`), the metrics (route-template labels, token and cost counters, the protected `/metrics`), the query-embedding cache, the usage report's arithmetic, the budget alarm and block, and the simulated generator.
- A 25-second Locust smoke run against the API on SQLite with the simulated model: sign-in, conversations, answer-stream parsing, error-event detection, exit code and the summary table all work. Search fails on SQLite, which has no full-text search, so that run produced no timings.

When the run is done, `python -m app.evaluation.results` adds the Locust table to [results](results.md). Also record here: hardware, providers, corpus size, users and duration, then the `summarise.py` table (p50/p95 of first token, complete answer and search, error rate, throughput), the Grafana stage breakdown, the `ef_search` sweep, and the query-cache hit rate.
