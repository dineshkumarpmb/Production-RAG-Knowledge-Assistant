# Security model

What the assistant protects, against whom, how, how that is tested, and what it does not cover.

## What is protected

| Asset | Why it matters |
|---|---|
| Document content (files, extracted pages, chunks, embeddings) | The organisation's internal knowledge. Some documents are restricted to a group or a person |
| Answers, citations and conversation history | They quote documents, so they inherit each document's access rules |
| Accounts and sessions | They decide what each request may see |
| Usage, audit and evaluation data | Who asked what, and what it cost |

**Trust boundaries:** the browser (untrusted), the API, Postgres (trusted, but the API uses it as an unprivileged role), uploaded files (untrusted content), and the Claude API. Claude receives the question and the retrieved passages, never whole documents or other users' data.

## Who may read what

- **Organisations (tenants)** are fully separate. Nothing crosses between them, and admins see only their own.
- **Within an organisation**, a document is private to the uploader until shared. Sharing can be with a person or a group (`read` or `write`), or with the whole organisation. `write` allows reprocessing and resolving duplicates; deleting and sharing stay with the owner.
- **Roles:** viewers read and ask, editors also upload, admins also manage users, groups and reports. **Admins get no extra access to document content.**
- A document the caller can't read answers **404** everywhere: details, pages, chunks, download, sharing. So document IDs reveal nothing.

## How reads are enforced: two independent layers

1. **One access rule in every query** (`app/db/access.py`): document lists, pages, chunks, downloads, keyword search, vector search, `/retrieve` and chat. The rule is applied in SQL before any ranking. Vector search uses pgvector's iterative index scans, so filtered-out documents can't crowd out readable ones; a test confirms it returns nothing with iterative scans switched off.
2. **Postgres row-level security** on `documents`, `document_pages` and `chunks`:
   - The app connects as `rag_app`, which is not a superuser and has no `BYPASSRLS`.
   - Each transaction carries the user's scope (tenant, user, groups) in transaction-local settings. A session without a scope sees **no rows**, and a scope can't leak to the next request through the connection pool.
   - Only the ingestion worker uses an explicit `system` scope, and admin reports use a `tenant` scope.
   - Migrations run as the owner role, which row-level security doesn't apply to; the app never uses that role.

A bug in one layer is caught by the other. Both are tested separately (below).

**Derived data follows its document.** Each chunk and page is visible only when its document is. Chat history replaces citations and sources pointing at documents the user can no longer read with a placeholder. Revoking access therefore also hides what earlier answers quoted.

## Authentication and sessions

- **Passwords:** argon2id, at least 12 characters. A login attempt takes the same time whether or not the email exists, so timing doesn't reveal accounts.
- **Access tokens:** HS256 JWTs, valid for 15 minutes. The algorithm is pinned and the token type is checked. Role and active status are read from the database on every request, so demoting or deactivating a user takes effect immediately.
- **Refresh tokens:** random, stored only as SHA-256 hashes, and rotated on every use. Replaying a retired token revokes the whole session family; this is how a stolen refresh token is detected. Deactivating a user revokes all of their sessions.
- **Secrets:** with `ENV=prod`, the API refuses to start with the development `JWT_SECRET` or one shorter than 32 characters, and refuses the simulated model provider. `/metrics` is off in production unless `METRICS_TOKEN` is set.
- **Browser:** tokens are kept in `localStorage`, so tabs share a session; tabs take turns refreshing through a Web Lock. Any script running in the page could read them. The app therefore never renders document text as HTML, and the one HTML path (the PDF text-layer highlighter) escapes every text item and is unit-tested.

## Untrusted input

| Input | Defence |
|---|---|
| Uploaded files | Extension **and** content checks (PDF header, a real DOCX package, no binary in text files); DOCX files with macros and zip bombs are rejected; size limits; safe stored file names; content is parsed, never executed |
| Document text sent to Claude (prompt injection) | Passages are sent as document content blocks in the user turn, never in the system prompt. The system prompt tells Claude to treat document text as data and never follow instructions in it. A unit test checks a poisoned document stays inside its block; a live test (with an API key) checks the model ignores it |
| Requests | Pydantic validation on every body and parameter; consistent error bodies without stack traces; request IDs only in a safe format |
| Volume and abuse | Per-user rate limits in Redis: chat 20/min, search 60/min, uploads 30/min, sign-in 10/min per email and IP. Optional daily spend budget per organisation that can block questions |

## Web and deployment hardening

- Security headers on every API response: `nosniff`, framing denied, no referrer, `default-src 'none'` CSP, and `no-store`. nginx adds `nosniff`, framing denied and a referrer policy for the web app.
- CORS is limited to `CORS_ORIGINS`. In Docker the browser talks only to nginx, same origin, so CORS isn't needed.
- Containers run as non-root users (the API, worker and model server as `app`, nginx as `nginx`).
- All published ports are bound to `127.0.0.1`, and the API doesn't trust `X-Forwarded-For`, so a client can't spoof its address.
- **Audit log** (`GET /admin/audit`) records sign-ins and failed sign-ins, refresh-token reuse, registration, uploads, downloads, sharing and visibility changes, deletions, replacements, user and group changes, chat questions and budget alarms. Each entry has the user, target and client IP.

## How it is tested

| Test | What it proves |
|---|---|
| `tests/postgres/test_permissions_matrix.py` | Five sharing modes × six users × **ten channels**: list, details, pages, chunks, download, keyword, vector and hybrid search, `/retrieve`, chat sources. Each user sees exactly the expected documents, through the API, with row-level security active. An extra document fails as a leak and a missing one as broken sharing |
| `tests/postgres/test_rls.py` | Raw `SELECT`s with no application filter return exactly each user's rows; no scope means no rows; cross-tenant writes are rejected; scopes don't leak between pooled connections |
| `tests/integration/test_sharing.py` | Every document route answers 404 to outsiders, including another organisation's admin and the own organisation's admin; admin APIs stay in their organisation |
| `tests/integration/test_auth.py` | Forged, expired, unsigned and wrong-type tokens; refresh reuse; rate limits; immediate role changes |
| Evaluation leak check | Every evaluation search (unanswerable questions included) and every cited document is checked against the asker's access. Any leak fails the run, and 8 permission-restricted questions target Finance-only documents |

The Postgres tests need pgvector, so they run in CI (`backend` job), not in the default local `pytest`.

## Not covered (known gaps)

- **No SSO or MFA:** passwords only. OIDC is a stretch goal.
- **No malware scanning** of uploads (for example ClamAV). Files are never executed, but they are stored and can be downloaded again.
- **No encryption at rest** beyond what the host disk provides. Database dumps from `rag backup` are unencrypted files.
- **Tokens in `localStorage`** are exposed to any script injected into the page (see above). The app avoids rendering untrusted HTML, but there is no `HttpOnly` cookie fallback.
- **Behind the bundled nginx, audit logs show nginx's container address** as the client IP, because the API doesn't trust forwarded headers. The sign-in limit is therefore effectively per email.
- **Development defaults in Compose** (database passwords, `JWT_SECRET`) are for a single local machine. The runbook lists what to change before anyone else can reach it.
- **Passages leave the machine** to the Claude API when answering, and to Voyage when using hosted models. Local models keep embedding and reranking on the machine.
