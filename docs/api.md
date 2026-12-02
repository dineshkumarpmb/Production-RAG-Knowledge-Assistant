# API

The REST API behind the web app. The full schema is [openapi.json](openapi.json). It is generated from the code by `python -m app.openapi_export` and checked in CI, so it stays current. A running API serves interactive documentation at http://localhost:8000/docs; in Docker, the web app reaches the same API under `/api/`.

## Signing in

```bash
# Create an organisation; its first user becomes the admin (off with ALLOW_REGISTRATION=false)
curl -X POST localhost:8000/auth/register -H 'Content-Type: application/json' \
     -d '{"organisation": "Acme", "email": "alice@acme.test", "password": "a-long-passphrase"}'

# Sign in (OAuth2 password form: username = email)
curl -X POST localhost:8000/auth/login -d 'username=alice@acme.test&password=a-long-passphrase'
# -> {"access_token": "...", "refresh_token": "...", "token_type": "bearer", "expires_in": 900}

TOKEN=...   # send it on every other call
curl -H "Authorization: Bearer $TOKEN" localhost:8000/documents
```

- Access tokens last 15 minutes. `POST /auth/refresh` with `{"refresh_token": ...}` returns a new pair and retires the old refresh token. Reusing a retired one signs out that whole session.
- Passwords need at least 12 characters.
- Everything except `/healthz`, `/readyz`, `/auth/register`, `/auth/login` and `/auth/refresh` needs the bearer token.

## Roles

| Role | Can |
|---|---|
| viewer | Read what has been shared with them, search, ask |
| editor | Also upload documents, and share and delete their own |
| admin | Also manage users and groups, see the audit log, ingestion, usage and evaluation reports. Admins get **no** extra access to document content |

Document access is per document: private to the owner, shared with users or groups (`read` or `write`), or with the whole organisation. A document the caller can't read answers **404** on every route, so IDs reveal nothing. See the [security model](security.md).

## Conventions

- **Errors** always have the same shape: `{"code": "not_found", "message": "Document not found.", "request_id": "..."}`. Validation errors are `422` with `code: validation_error`.
- **Request IDs:** every response carries `X-Request-ID`. Send your own (`[A-Za-z0-9._-]{1,64}`) to correlate it with your logs. The same ID is in the server logs, in the trace, and in the chat `done`/`error` events.
- **Rate limits:** chat 20/min, search 60/min, uploads 30/min per user; sign-in 10/min per email and IP. Over the limit you get `429` with `Retry-After`.
- **Lists** take `limit` and `offset`.
- **Uploads** are `multipart/form-data` with a `file` field, up to 50 MB by default. The answer is `202`: processing continues in the background, so poll `GET /documents/{id}` until `status` is `ready` or `failed`.

## Asking a question (streaming)

`POST /chat/{conversation_id}/messages` with `{"content": "...", "filters": {...}}` answers as Server-Sent Events:

| Event | When | Payload |
|---|---|---|
| `sources` | Before generation | The passages the answer will use (document, pages, heading path, score), the search query used, `not_found`, `degraded` |
| `delta` | Repeated | A piece of answer text |
| `citation` | Repeated | A cited passage: document, pages, chunk IDs, quoted text, and where in the answer its span starts |
| `reset` | Rare | Discard the text so far (a refusal, or a fallback model restarting the answer) |
| `done` | Last | Final text, cited spans, citations, model, stop reason, tokens, cost, timings, `message_id` |
| `error` | Instead of `done` | `code` (`llm_not_configured`, `llm_rate_limited`, `llm_unavailable`, `llm_bad_request`, `internal_error`), `retryable`, and whether partial text was sent |

The request needs a bearer token and a body, so browsers read it with `fetch()` rather than `EventSource`. If the client disconnects, the answer stops (no more tokens are billed) and the partial answer is saved. With a daily budget set to `block`, questions over budget get `429` with `code: budget_exceeded`.

```bash
CID=$(curl -s -X POST -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{}' localhost:8000/chat | jq -r .id)
curl -N -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     -d '{"content": "What is the hotel limit in Paris?"}' localhost:8000/chat/$CID/messages
```

## Endpoints

Generated from the code; the request and response shapes are in [openapi.json](openapi.json).

<!-- endpoints:start -->

### Auth

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/auth/register` | Create an organisation and its first user, who becomes its administrator. |
| `POST` | `/auth/login` | OAuth2 password flow: `username` is the email address. |
| `POST` | `/auth/refresh` | Exchange a refresh token for a new token pair; the old refresh token is retired. |
| `POST` | `/auth/logout` | Revoke the refresh token's whole family (this browser's session). |
| `GET` | `/auth/me` | The signed-in user: ID, email, role, organisation and group names. |

### Documents

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload a document (editors and admins). Parsing happens in the background; poll `GET /documents/{id}`. New documents are private to the uploader until shared. |
| `GET` | `/documents` | Documents the caller can read, newest first; filter by `status`. |
| `GET` | `/documents/{document_id}` | One document's details and processing status. |
| `PATCH` | `/documents/{document_id}` | Share with the whole organisation (`tenant`) or make private again (`private`). |
| `DELETE` | `/documents/{document_id}` | Delete a document, its pages, chunks and stored file (owner or admin). |
| `GET` | `/documents/{document_id}/file` | The original file, e.g. for opening a cited page in the viewer. |
| `GET` | `/documents/{document_id}/pages` | Cleaned page text with heading positions (useful for checking parser output). |
| `GET` | `/documents/{document_id}/chunks` | Chunks with their page ranges and heading paths (embeddings omitted). |
| `GET` | `/documents/{document_id}/access` | Who can read or write this document (owner and admins). |
| `POST` | `/documents/{document_id}/access` | Grant a user or group of the same organisation read or write access (or change it). |
| `DELETE` | `/documents/{document_id}/access/{entry_id}` | Remove one sharing entry (owner and admins). |
| `POST` | `/documents/{document_id}/reprocess` | Re-run ingestion (e.g. after a failure or a parser upgrade). Replaces pages and chunks. |
| `POST` | `/documents/{document_id}/near-duplicate` | Decide what to do when an upload is nearly identical to an existing document. |

### Search

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/search` | Hybrid (keyword + vector) search over the chunks of documents the user can read. |
| `POST` | `/retrieve` | The context an answer would be grounded in: hybrid search, reranking, then adjacent chunks merged into passages within a token budget. |

### Chat

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/chat` | Start a conversation. |
| `GET` | `/chat` | The caller's conversations, most recently active first. |
| `GET` | `/chat/{conversation_id}` | A conversation with its messages and their citations. |
| `PATCH` | `/chat/{conversation_id}` | Rename a conversation. |
| `DELETE` | `/chat/{conversation_id}` | Delete a conversation and its messages. Query logs are kept (unlinked) for cost and quality reporting. |
| `POST` | `/chat/{conversation_id}/messages` | Answer a question from the user's documents, streamed as Server-Sent Events: `sources`, then `delta` / `citation` (repeated), then `done` (or `error`). |

### Directory

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/directory` | Active users and groups of the caller's organisation (IDs and names), for sharing. |

### Admin

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/admin/users` | Users of the admin's organisation, with their groups. |
| `POST` | `/admin/users` | Add a user to the admin's organisation with a role. |
| `PATCH` | `/admin/users/{user_id}` | Change a user's role or deactivate them (which also signs them out everywhere). |
| `GET` | `/admin/groups` | Groups of the admin's organisation, with their members. |
| `POST` | `/admin/groups` | Create a group. |
| `DELETE` | `/admin/groups/{group_id}` | Delete a group; documents shared with it are no longer shared with its members. |
| `PUT` | `/admin/groups/{group_id}/members/{user_id}` | Add a user to a group. |
| `DELETE` | `/admin/groups/{group_id}/members/{user_id}` | Remove a user from a group. |
| `GET` | `/admin/audit` | Security-relevant actions in the admin's organisation, newest first. |
| `GET` | `/admin/ingestion-report` | Corpus-wide ingestion numbers for the admin's tenant: chunks, duplicates, embedding cost. Counts every document of the tenant (tenant-wide RLS scope); returns no content. |
| `GET` | `/admin/eval-runs` | Recorded evaluation runs of this organisation (python -m app.evaluation.*), newest first. Headline metrics only; per-question results stay in the report files. |
| `GET` | `/admin/usage` | Spend and latency of this organisation's questions over the last `days` UTC days (including today). Costs cover answers, query rewriting, summaries and hosted reranking. |
| `POST` | `/admin/search/debug` | Keyword, vector and fused rankings side by side, with tunable parameters. With `rerank`, each hit also shows its rank before reranking (`fused_rank`). |

### Health

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Liveness: the process is up. |
| `GET` | `/readyz` | Readiness: the database and Redis are reachable. |

<!-- endpoints:end -->

Outside the schema: `GET /metrics` serves Prometheus metrics, token-protected with `METRICS_TOKEN` ([performance](performance.md)).
