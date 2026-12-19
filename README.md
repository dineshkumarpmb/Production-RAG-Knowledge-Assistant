# Production RAG Knowledge Assistant

Businesses keep their knowledge in PDFs, policies, reports and technical documents. This assistant answers questions from those documents. Every answer cites the exact passage and page it came from, and it says "not found in your documents" rather than guessing. It only ever uses documents the person asking is allowed to read.

It runs entirely on one machine with Docker Compose. Documents, embeddings and the reranker stay local by default; only the question and the retrieved passages are sent to Claude to write the answer.

**Highlights**
- **Hybrid retrieval:** Postgres full-text search plus pgvector embeddings, fused with Reciprocal Rank Fusion, then reranked by a cross-encoder.
- **Grounded, cited answers** streamed from Claude, using the API's native citations. Each citation opens the source PDF at the cited page with the quote highlighted.
- **Permission-aware throughout:** private, group, person and organisation-wide sharing, enforced in the application and again by Postgres row-level security. A 10-channel permission matrix and a leak check on every evaluation search confirm it.
- **Measured, not asserted:** a 197-question labelled evaluation set over 68 public documents, LLM judges checked against human labels, and generated results tables.
- **Operable:** traces, metrics, a Grafana dashboard, per-question cost with a daily budget, a load test, backups, migrations and CI.

## Status

Phases 0 to 11 of [PLAN.md](PLAN.md) are built and tested, and Phase 12's documentation and results report are done; its stretch goals (OCR, SSO, connectors and others) are not started. Several results still need runs this development machine can't do (6 GB of RAM, no Anthropic key):

| Not done yet | What it needs |
|---|---|
| Retrieval and answer evaluation on the 68-document set | The stack running with about 5 GB free, an Anthropic key for answers (about $2.60 for the test split) |
| Human review of the 197 questions; judge agreement on 50+ hand labels | A person |
| Load test (20 users) | A machine with about 8 GB free |
| First green CI run of the backend job | [In progress](.github/workflows/ci.yml): a redis-py 8 typing fix was pushed after the first run |
| Demo recording; the "what moved the needle" write-up | A running stack; measured ablations |

## Architecture

```mermaid
flowchart LR
  user([Browser]) --> web["frontend<br/>nginx: React app,<br/>/api/ proxy"]
  web --> api["api<br/>FastAPI"]
  api -->|"search, chat, docs<br/>(row-level security)"| pg[("Postgres 16<br/>pgvector · full text")]
  api --> redis[("Redis<br/>queue · rate limits")]
  api -->|"embed query, rerank"| models["models<br/>bge-m3 · cross-encoder"]
  api -->|"cited answer (stream)"| claude{{"Claude API"}}
  redis --> worker["worker<br/>Celery ingestion"]
  worker --> pg
  worker --> models
  worker --> files[("uploads volume")]
  api --> files
  api -.->|"traces, metrics"| obs["Jaeger · Prometheus<br/>Grafana (optional)"]
```

**A question, step by step:**
1. A follow-up question is rewritten into a standalone query by a small model. A first question is used as asked.
2. Keyword and vector search run concurrently, filtered to what the user may read.
3. The results are fused with RRF, and the top 30 are reranked by a cross-encoder.
4. Neighbouring chunks are merged into passages within a 3,000-token budget, and the passages are streamed to the browser.
5. Claude writes the answer from those passages only. Citations come back from the API and are mapped to their chunks, pages and documents.
6. If nothing relevant was found, the assistant says so without calling the model.

**Ingestion:** upload, validate (type, content, size, macros, zip bombs), parse (PyMuPDF, python-docx, Markdown), clean, chunk by heading (about 500 tokens with 15% overlap), embed (cached by text hash), index, and flag exact and near duplicates.

Details: [how each part works](docs/components.md).

## Quick start

```bash
cp .env.example .env              # optional: ANTHROPIC_API_KEY to answer questions
./scripts/rag up                  # or: make up   or: docker compose up -d --build --wait
./scripts/rag seed --sample       # demo organisation, users and 4 documents
```

Open **http://localhost:8080** and sign in as `eval-staff@example.com` or `eval-finance@example.com`; the password is in `.demo-password`. Ask *"What is the hotel limit in Paris?"* as both. The travel policy is shared with Finance only, so one user gets a cited answer and the other gets "not found".

The first start builds the images and downloads the local models (about 2.5 GB), and needs about 5 GB of free RAM. With less, use `./scripts/rag up --hosted` (Voyage models; needs a key). The API is at http://localhost:8000/docs. **How to use it, step by step: [user guide](docs/user-guide.md).** Setup, demo data, backups, migrations and troubleshooting: [runbook](docs/runbook.md).

## Results

<!-- results:start -->

| Measure | Result |
|---|---:|
| Recall@5 (hybrid + rerank) | 1.000 |
| MRR (hybrid + rerank) | 0.958 |
| nDCG@10 (hybrid + rerank) | 0.969 |

Retrieval figures are from the 4-document sample, not the 68-document evaluation set. Answer quality, latency and cost are not measured yet.

Full tables, intervals and sources: [docs/results.md](docs/results.md).

<!-- results:end -->

## Design decisions and trade-offs

| Decision | Why | Cost of it |
|---|---|---|
| **One Postgres** for documents, vectors (pgvector HNSW), full-text search and permissions | One system to back up and secure; permission filters and both searches share one SQL rule and one transaction | Less vector-search tuning than a dedicated engine. Filtered HNSW needs iterative scans to keep recall, which are switched on and tested |
| **Hybrid search with RRF**, not one retriever | Keyword search catches identifiers (`PR.AA-01`, form numbers) that embeddings blur; vectors catch paraphrases. RRF fuses ranks without calibrating scores | Two queries per search (concurrent), and one more setting (`k`) to tune |
| **Cross-encoder reranking** (local MiniLM by default) | Reads the question and passage together; cheap and private | The small English model did not help on the sample and scores paraphrases low. `bge-reranker-v2-m3` or Voyage are better but need more memory or a key |
| **Native Claude citations** (passages as document blocks, paragraphs as citable blocks) | The API attaches each citation to exact source text, so citations can't be invented as `[n]` markers can | Tied to the Anthropic API's citation format |
| **No model call when retrieval finds nothing** | "Not found" costs nothing and can't be talked into a guess | A wrong retrieval miss becomes a refusal (measured as false refusals) |
| **Two permission layers:** an application filter in every query, plus Postgres row-level security as the app role | A bug in one layer is caught by the other; unreadable documents answer 404 everywhere | Every session must carry the user's scope; ingestion runs with an explicit system scope |
| **Local by default**, hosted optional | Documents never leave the machine except as passages sent to Claude; no keys needed to try it | CPU models are slow on small machines (seconds per query embedding at 6 GB RAM) |
| **Evaluation with verified gold pages and a frozen test split** | Each gold page's quote must appear in the extracted text, so a wrong page fails validation; tuning on dev keeps test honest | Questions were drafted by Claude; human review is pending |
| **Judge model differs from the answer model** (Sonnet judges Opus) | Avoids a model grading itself | Still an LLM. Agreement with human labels must be measured before trusting it |
| **Access tokens in `localStorage`** | Tabs and reloads stay signed in without cookies, CSRF handling or a session store | A script injected into the page could read them, so the app never renders document text as HTML |

## Known limitations

- **No OCR:** scanned PDFs are flagged (`needs_ocr`), not read. Tables are read as flattened text, and images are ignored.
- **Page numbers in DOCX** come from Word's saved layout when present, otherwise from an estimate (every ~3,000 characters), which is labelled as such.
- **English-first:** the default reranker and the evaluation set are English. bge-m3 embeddings are multilingual.
- **Single machine:** one API process with in-process caches and a per-process budget alarm (Redis-backed rate limits are shared). No high availability.
- **Budget control is soft at the edge:** each concurrent request can overshoot the daily budget by one answer.
- **No SSO**, connectors (Drive, Confluence) or document version diffs. These are stretch goals ([PLAN.md](PLAN.md), Phase 12).
- The evaluation set is **not yet human-reviewed** (`eval/datasets/REVIEW.md`), and the results above are partial (see Status).

## Documentation

| | |
|---|---|
| [docs/user-guide.md](docs/user-guide.md) | **Start here:** running the application and using it (library, sharing, chat, sources, administration) |
| [docs/screenshots/demo/](docs/screenshots/demo/README.md) | A screenshot tour of every page, with screen recordings (demo data) |
| [docs/components.md](docs/components.md) | How each part works: ingestion, chunking, retrieval, reranking, answers, permissions, conversations, web app |
| [docs/security.md](docs/security.md) | Security model and threat analysis |
| [docs/evaluation.md](docs/evaluation.md) | Evaluation methodology; commands and metric definitions in [eval/README.md](eval/README.md) |
| [docs/results.md](docs/results.md) | Measured results (generated) |
| [docs/cost.md](docs/cost.md) | What a question costs, and why |
| [docs/performance.md](docs/performance.md) | Tracing, metrics, dashboard, budget, performance work, load testing |
| [docs/api.md](docs/api.md) | API overview; the full schema is [docs/openapi.json](docs/openapi.json) |
| [docs/runbook.md](docs/runbook.md) | Running it: setup, seed, backup and restore, migrations, troubleshooting |
| [PLAN.md](PLAN.md) | The implementation plan |

## Development

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e ".[dev]"
pytest              # SQLite and an in-process queue; Postgres-only tests are skipped
ruff check . && ruff format --check . && mypy app

# Full suite on real Postgres + pgvector (includes search and permission tests). Wipes the database.
docker compose up -d postgres
docker compose exec postgres psql -U rag -c "CREATE DATABASE rag_test"   # once
TEST_DATABASE_URL=postgresql+psycopg://rag:rag@localhost:5433/rag_test pytest

cd ../frontend && npm install && npm run dev       # http://localhost:5173, /api proxied to :8000
```

`make check` runs the CI checks locally. CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) also runs the Postgres suite, Playwright, a smoke evaluation with the real models, and the image builds. After an evaluation run, `python -m app.evaluation.results` regenerates the results above and [docs/results.md](docs/results.md).
