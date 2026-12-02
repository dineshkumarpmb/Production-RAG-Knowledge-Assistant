# Local runbook

Running the assistant on one machine: setup, demo data, day-to-day operations, backup and restore, migrations, and troubleshooting. Everything runs in Docker Compose; nothing is deployed anywhere.

Commands use `./scripts/rag` (bash on Linux and macOS, Git Bash on Windows) or the equivalent `make` target. Each section also shows the plain `docker compose` command, so nothing depends on the helper.

## What you need

| | Local models (default) | Hosted models (`--hosted`) |
|---|---|---|
| Docker | Docker Desktop or Engine with Compose v2.20+ | same |
| Free RAM | about 5 GB (models 2.5 GB, Postgres, API, worker, web) | about 1.5 GB |
| Disk | about 9 GB (images 5 GB, models 2.5 GB, data) | about 2 GB plus data |
| Keys | none to search; `ANTHROPIC_API_KEY` to answer questions | plus `VOYAGE_API_KEY` |
| First start | 10–30 min (image build, then a 2.5 GB model download) | a few minutes |

Without `ANTHROPIC_API_KEY`, everything except answering works: upload, processing, the library, search and administration. A question then fails with a clear "Claude API key is not set" message. The observability profile (Jaeger, Prometheus, Grafana) needs about 1 GB more.

## First run

```bash
git clone <repo> && cd Production-RAG-Knowledge-Assistant
cp .env.example .env            # optional: add ANTHROPIC_API_KEY (and change secrets, below)
./scripts/rag up                # or: make up   or: docker compose up -d --build --wait
./scripts/rag seed --sample     # 4 documents and demo users, about a minute
```

Open http://localhost:8080 and sign in as one of the demo users. The password is in `.demo-password`, or is `RAG_PASSWORD` if you set it.

| Account | Role | Sees |
|---|---|---|
| `eval-admin@example.com` | admin | Users, groups, usage and ingestion reports; uploads |
| `eval-staff@example.com` | viewer | Documents shared with the whole organisation |
| `eval-finance@example.com` | viewer, in the Finance group | Those plus the Finance-only documents |

**To see access control at work:** ask "What is the hotel limit in Paris?" as `eval-staff`. The travel policy is Finance-only, so the answer is "not found in your documents", and no travel document is retrieved or cited. Ask the same question as `eval-finance` and the answer comes back with a citation.

`./scripts/rag seed` (without `--sample`) loads the full evaluation corpus instead: 68 public-domain US government documents and about 2,500 pages, four of them Finance-only. It downloads them first and checks each file's checksum. Processing takes an hour or more on CPU and a few minutes with hosted embeddings. Seeding is safe to re-run: files already uploaded come back as duplicates.

**Change before anyone else can reach the machine:** `JWT_SECRET` (32+ random characters), `POSTGRES_PASSWORD` and `APP_DB_PASSWORD` (before the first start: they are stored in the database volume), and `ALLOW_REGISTRATION=false` once your organisation exists. All ports are bound to `127.0.0.1`.

### What starts, in order

```
postgres, redis ──healthy──> migrate (alembic upgrade head, then exits)
                                │ completed successfully
models (loads bge-m3 + reranker; healthy once loaded) ──healthy──> api (/readyz), worker (celery ping)
                                                                     │ healthy
                                                                   frontend (nginx :8080; /api/ -> api)
```

A failed migration stops the API and worker from starting, so nothing runs against a half-migrated database. `./scripts/rag up` waits until every service is healthy (`--wait`) and prints the URL.

| URL | What |
|---|---|
| http://localhost:8080 | Web app |
| http://localhost:8000/docs | API (interactive docs) |
| http://localhost:16686, :9090, :3000 | Jaeger, Prometheus, Grafana (with `--observability`) |

## Variants

| Command | Use |
|---|---|
| `./scripts/rag up --hosted` | Voyage embeddings and reranking, no `models` container (`docker-compose.hosted.yml`). Add `BACKEND_EXTRAS=` for an image without PyTorch |
| `./scripts/rag up --gpu` | Local models on an NVIDIA GPU (`docker-compose.gpu.yml`; needs the NVIDIA Container Toolkit; about 6 GB more disk for CUDA PyTorch) |
| `./scripts/rag up --local` | Back to the default |
| `./scripts/rag up --observability` | Adds Jaeger, Prometheus and Grafana (docs/performance.md) |

The chosen variant is remembered in `.compose-variant` for later commands. With plain Compose, pass the files yourself: `docker compose -f docker-compose.yml -f docker-compose.hosted.yml up -d`.

**Switching embedding models** (local ↔ hosted, or a different model) needs the documents re-embedded, because the vectors of different models can't be compared. Chunks keep their embedding model, so search uses only matching vectors until then. Run:

```bash
docker compose exec worker celery -A app.workers.celery_app:celery_app call ingestion.reembed_stale
```

## Day to day

| Task | Helper | Plain Compose |
|---|---|---|
| Status and health | `rag status` | `docker compose ps` |
| Logs (all, or one service) | `rag logs worker` | `docker compose logs -f --tail=200 worker` |
| Stop / start | `rag down` / `rag up` | `docker compose down` / `up -d --wait` |
| Database shell | `rag psql` | `docker compose exec postgres psql -U rag -d rag` |
| Shell in the API container | `rag shell` | `docker compose exec api sh` |
| Retrieval evaluation (free) | `rag eval retrieval --split dev` | `docker compose exec api python -m app.evaluation.retrieval --split dev` |
| Answer evaluation (paid; asks first) | `rag eval answers --split test --batch` | `docker compose exec api python -m app.evaluation.answers ...` |
| CI checks locally (no Docker) | `make check` | see `.github/workflows/ci.yml` |

Evaluation reports are written to `eval/reports/` on the host (the API container mounts `./eval`).

`down` keeps all data. Data lives in three volumes: `pgdata` (the database), `uploads` (the original files) and `hf_cache` (downloaded models).

## Backup and restore

```bash
./scripts/rag backup                     # -> backups/<UTC time>/db.dump, uploads.tgz, alembic-revision.txt
./scripts/rag restore backups/20261202-101500
```

- **Backup** runs while the app is up. `pg_dump --format=custom` takes a consistent snapshot, and the uploaded files are archived from the `uploads` volume. Files uploaded during the backup may be in one part and not the other; take backups when nobody is uploading, or re-run.
- **Restore** asks for confirmation (`--yes` skips the question). It stops the frontend, API and worker, restores the database in one transaction (`pg_restore --clean --if-exists --single-transaction`, so a failed restore changes nothing), replaces the uploaded files, then starts everything again. `migrate` runs on start, so a backup from an older version is upgraded to the current schema.
- **Restoring into a fresh machine:** `rag up` first (creates the roles and schema), then `rag restore ...`.
- **Restoring a backup newer than the code** (a newer migration than this checkout knows) fails at `migrate`. Check out the matching version, whose revision is in `alembic-revision.txt`.
- **Embeddings are in the database**, so a restore needs no re-processing. The downloaded models are not backed up; they download again if needed.
- Manual equivalent:
  ```bash
  docker compose exec -T postgres pg_dump -U rag -d rag --format=custom > db.dump
  docker compose exec -T api tar czf - -C /data uploads > uploads.tgz
  docker compose stop frontend api worker
  docker compose exec -T postgres pg_restore -U rag -d rag --clean --if-exists --single-transaction < db.dump
  docker compose run --rm --no-deps -T --entrypoint sh api -c 'rm -rf /data/uploads/* && tar xzf - -C /data' < uploads.tgz
  docker compose up -d --wait
  ```

## Migrations

Migrations run automatically on every start (the `migrate` service). To inspect them or roll back:

```bash
./scripts/rag migrations          # current revision and history
./scripts/rag rollback            # one step back (asks first; stops the app)
./scripts/rag rollback 0005       # back to a given revision
```

**Rollback procedure:**

1. `./scripts/rag backup`. Downgrades can drop columns or tables, and their data with them. For example, rolling back 0007 drops the `eval_runs` table.
2. `./scripts/rag rollback <revision>`. This stops the API, worker and frontend, then runs `alembic downgrade`.
3. Check out the code version that matches that revision. Starting the newer code would run `migrate` and upgrade again.
4. `./scripts/rag up`.

If the downgrade fails halfway, restore the backup from step 1. Every migration's downgrade is exercised by the tests: `tests/integration/test_migrations.py` upgrades to the latest revision and downgrades all the way back. That test uses SQLite; Postgres-specific steps such as row-level security are covered only on upgrade.

## Clean reset

```bash
./scripts/rag reset          # deletes the database and uploaded files; keeps the downloaded models
./scripts/rag reset --all    # also deletes the models (2.5 GB download on the next start)
```

Both ask first. Plain Compose: `docker compose down -v` removes every volume, the models included.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `rag up` waits a long time on `models` | First start: the 2.5 GB download. Follow it with `rag logs models`. The health check allows 30 minutes |
| `models` restarts or the machine swaps heavily | Not enough RAM. Set `LOCAL_MODEL_DTYPE=float16` (halves the model memory), use `--hosted`, or close other programs. Check with `docker stats` |
| `port is already allocated` | Something else uses 8080, 8000, 5433 or 6379. Set `WEB_PORT`, `POSTGRES_PORT` or `REDIS_PORT` in `.env` |
| `migrate` exited with an error; api never starts | `docker compose logs migrate`. A backup newer than the code, or a wrong `POSTGRES_PASSWORD` for an existing volume (the password is fixed at the volume's first start) |
| Documents stay `queued` | The worker is down or unhealthy: `rag status`, `rag logs worker`. After it restarts, use **Reprocess** on the document |
| Documents end `failed` | The reason is on the document (`error`). Scanned PDFs with no text layer need OCR, which is not included |
| Questions fail "Claude API key is not set" | Add `ANTHROPIC_API_KEY` to `.env`, then `rag up` |
| Answers stop mid-stream behind another proxy | It must not buffer Server-Sent Events. The bundled nginx sets `proxy_buffering off` for `/api/` |
| Search results look wrong after changing models | Re-embed (see "Switching embedding models") |
| `$'\r': command not found` running `scripts/rag` | The script was checked out with Windows line endings. `git rm --cached scripts/rag && git checkout scripts/rag` (`.gitattributes` keeps it LF) |
| Sign-in works, then everything is 401 | The `JWT_SECRET` changed, which invalidates existing tokens. Sign in again |
| `rag seed` says the password is wrong | The demo accounts already exist with another password. Use that one (`RAG_PASSWORD=...`), or `rag reset` |
