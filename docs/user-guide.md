# User guide

How to start the Knowledge Assistant, and how to use it: uploading documents, sharing them, asking questions, checking the sources, and running the organisation as an administrator.

- [Part 1: Run the application](#part-1-run-the-application)
- [Part 2: Use the application](#part-2-use-the-application)
- [Part 3: Common questions](#part-3-common-questions)
- [Part 4: Screenshots and screen recordings](#part-4-screenshots-and-screen-recordings)

To see every page before installing anything, look at the [screenshot tour](screenshots/demo/README.md).

---

## Part 1: Run the application

### What you need

- **Docker Desktop** (Windows or Mac) or Docker Engine with Compose (Linux), running.
- **Git**. On Windows, Git for Windows also provides **Git Bash**, which runs the `./scripts/rag` helper.
- **About 5 GB of free memory and 9 GB of disk** for the default local models. With less memory, use hosted models ([below](#with-less-memory-hosted-models)).
- **An Anthropic API key** to get answers. Without it you can still upload, search and browse; asking a question shows "The Claude API key is not set."

### Start it (the quick way)

Run these in a terminal: Git Bash on Windows, or any terminal on Mac and Linux.

```bash
git clone https://github.com/dineshkumarpmb/Production-RAG-Knowledge-Assistant.git
cd Production-RAG-Knowledge-Assistant

cp .env.example .env               # then open .env and set ANTHROPIC_API_KEY=sk-ant-...
./scripts/rag up                   # builds and starts everything, waits until it is ready
./scripts/rag seed --sample        # optional: demo organisation, users and 4 documents
```

When `up` prints **Ready**, open **http://localhost:8080**.

The first start takes 10–30 minutes, because it builds the images and downloads the AI models (about 2.5 GB). Later starts take under a minute.

### The same with plain Docker Compose (PowerShell, cmd or any shell)

```powershell
git clone https://github.com/dineshkumarpmb/Production-RAG-Knowledge-Assistant.git
cd Production-RAG-Knowledge-Assistant
copy .env.example .env                       # macOS/Linux: cp .env.example .env ; then add ANTHROPIC_API_KEY
docker compose up -d --build --wait          # start everything and wait until healthy

# optional demo data (choose your own password, at least 12 characters)
docker compose exec -e RAG_PASSWORD=choose-a-password api python -m app.evaluation.load_corpus --sample
```

### Everyday commands

| What | Helper (Git Bash, macOS, Linux) | Plain Docker Compose |
|---|---|---|
| Start | `./scripts/rag up` | `docker compose up -d --wait` |
| Stop (keeps all data) | `./scripts/rag down` | `docker compose down` |
| Is everything healthy? | `./scripts/rag status` | `docker compose ps` |
| Follow the logs | `./scripts/rag logs` or `./scripts/rag logs worker` | `docker compose logs -f worker` |
| Back up documents and data | `./scripts/rag backup` | see [runbook](runbook.md#backup-and-restore) |
| Restore a backup | `./scripts/rag restore backups/<time>` | see [runbook](runbook.md#backup-and-restore) |
| Delete all data and start clean | `./scripts/rag reset` | `docker compose down -v` (also deletes the models) |

With `make` installed, the same commands are `make up`, `make down`, `make status`, `make logs s=worker`, `make seed-sample`, `make backup` and `make reset`.

### Where things are

| Address | What |
|---|---|
| http://localhost:8080 | **The application** |
| http://localhost:8000/docs | The API, with interactive documentation |
| http://localhost:3000 | Grafana dashboard (only with `./scripts/rag up --observability`) |

Everything listens on this computer only (127.0.0.1); other machines can't reach it.

### With less memory: hosted models

The local AI models need about 2.5 GB of memory. To use Voyage AI's hosted models instead, add `VOYAGE_API_KEY=...` to `.env`, then:

```bash
./scripts/rag up --hosted
# or: docker compose -f docker-compose.yml -f docker-compose.hosted.yml up -d --build --wait
```

`./scripts/rag up --local` switches back. After switching between local and hosted models, existing documents need re-embedding ([runbook](runbook.md#variants)).

### For developers: run the code without Docker images

The database, Redis and the model server still run in Docker; the API, worker and web app run from source, with live reload.

```bash
docker compose up -d postgres redis models        # infrastructure only

cd backend
python -m venv .venv
source .venv/bin/activate                          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp ../.env.example .env                            # then uncomment MODEL_SERVER_URL=http://localhost:8001
alembic upgrade head                               # create the database tables

uvicorn app.main:app --reload --port 8000                                          # terminal 1: API
celery -A app.workers.celery_app:celery_app worker -Q ingestion --loglevel=INFO   # terminal 2: worker
#   on Windows add: --pool=solo

cd ../frontend                                     # terminal 3: web app
npm install
npm run dev                                        # http://localhost:5173 (calls the API on :8000)
```

Checks before committing: `make check`, or the commands in the [README](../README.md#development).

---

## Part 2: Use the application

### Who can do what

| Role | Can |
|---|---|
| **Viewer** | Read documents shared with them, ask questions, open sources |
| **Editor** | Everything a viewer can, plus upload documents and share or delete their own |
| **Admin** | Everything an editor can, plus manage people and groups, and see usage, ingestion, evaluation and audit reports. Admins **do not** see other people's private documents |

### Getting started

**A new organisation:** on the sign-in page choose **Create one**, then enter the organisation name, your email and a password of at least 12 characters, and click **Create organisation**. You become its administrator. Add your colleagues from **Admin → Users**; there is no self sign-up for an existing organisation.

**The demo** (after `seed --sample`): sign in with one of these accounts. The password is in the `.demo-password` file in the project folder, or is the one you chose.

| Account | Sees |
|---|---|
| `eval-admin@example.com` | Administration; owns the demo documents |
| `eval-staff@example.com` | The three documents shared with everyone |
| `eval-finance@example.com` | Those, plus the travel policy, which only the Finance group can read |

Try asking *"What is the hotel limit in Paris?"* as staff and then as finance. Staff gets "Not found in your documents"; finance gets an answer citing the travel policy.

You stay signed in across tabs and reloads. **Sign out** (top right) signs out every tab.

### Library: adding and managing documents

Open **Library** in the top bar.

**Upload** (editors and admins): drag files onto **Drop files here**, or click **Choose files**. You can add several at once. Accepted: PDF, DOCX, TXT and Markdown, up to 50 MB each.

Each document shows a status that updates by itself:

| Status | Meaning |
|---|---|
| queued, parsing, embedding | Being processed; a few seconds for a short file, a few minutes for a long PDF |
| **ready** | Searchable; it can now be used in answers |
| **failed** | Hover over it for the reason; click **Retry** after fixing the cause |

Other labels you may see:
- **mostly scanned: text may be missing.** The PDF is mostly images of pages. Text inside images is not read; there is no OCR.
- **A near-duplicate prompt.** The new file is almost identical to one already in the library. Choose **Replace old** (keep only the new one) or **Keep both**.
- **Re-uploading the exact same file** doesn't create a copy; you get the existing document.

**Share** a document you own (or as an admin):
1. Click **Share** next to it.
2. Under **Who can find it**, choose **Only the owner and the people and groups below**, or **Everyone in *your organisation* (read only)**.
3. To add someone, pick a person or group under **Add a person or group…**, choose **can read** or **can reprocess**, and click **Share**. **Remove** takes it away again.

New documents are **private to you** until you share them. Sharing takes effect at once, and so does removing it: earlier answers that cited the document then show a lock instead of its text.

**Delete** removes the document, its file and everything derived from it.

### Chat: asking questions

Open **Chat**. Type a question in the box at the bottom and press **Enter** or click **Ask**. **Shift + Enter** starts a new line.

- The answer appears as it is written. **Stop** ends it early; what was written so far is kept.
- **Numbered citations** follow the sentences they support. Hover over a number to see the document, page and quoted text; click it to open the source at that page.
- **Follow-up questions** work naturally. After "What is the hotel limit?", asking "what about contractors?" is understood in context.
- Answers come **only from documents you can read**. If they don't contain the answer, you get **Not found in your documents** rather than a guess.
- **Conversations** are listed on the left. Click **New chat** to start fresh. Each conversation can be renamed (**Rename**) or deleted.

**Notes that can appear under an answer:**

| Note | What it means |
|---|---|
| Partially grounded: much of this answer has no citation | Check the sources before relying on it |
| Searched by keyword only / Results were not reranked | Part of the search system was unavailable; the answer may be less complete |
| The answer was cut off at the length limit | Ask a narrower question |
| The model declined to answer this question | Refused for safety reasons |
| Stopped before the answer finished | You clicked Stop or closed the page |
| An error with **Try again** | The AI service failed or was busy; Try again asks the same question once more |

**Details** under an answer shows how it was produced:
- the search query used (for follow-ups, the rewritten question);
- the passages given to the model, with their scores;
- the model, tokens, cost and timings;
- a request ID, which an administrator can use to trace a problem.

### Reading the source

Clicking a citation opens the document at the cited page with the quoted text highlighted. Use **‹ ›** to turn pages, **Download** for the original file, and **← Back** to return to the chat. For DOCX, TXT and Markdown, the page text is shown; Word pages are approximate when the file has no saved page layout, and the page says so.

### Administration

Open **Admin** (administrators only). It has six tabs:

| Tab | What you can do |
|---|---|
| **Users** | Add a user (email, initial password, role: viewer, editor or admin), change roles, **Deactivate** or **Reactivate**. Changes apply immediately, and deactivating signs the person out everywhere |
| **Groups** | Create a group (for example *Finance*), **Add a member…**, remove members, **Delete group**. Share documents with a group instead of person by person |
| **Usage** | Questions and spend for the last 7, 30 or 90 days: spend per day, per person and per model, cost per question, response times, and today's spend against the daily budget (a banner appears when it's exceeded) |
| **Ingestion** | Documents by status, pages, chunks, duplicate uploads, near-duplicates, and the cost of embedding |
| **Evaluation** | Results of quality evaluation runs, when your team runs them |
| **Audit log** | Who signed in, uploaded, downloaded, shared, deleted or asked what, and when. Filter by action |

To limit spending, set `DAILY_BUDGET_USD` in `.env` (and `BUDGET_ACTION=block` to stop questions once it is reached), then run `./scripts/rag up` again.

---

## Part 3: Common questions

**Why does it say "Not found in your documents" when I know the answer exists?**
- The document may not be shared with you; ask its owner.
- It may still be processing; check that its status is **ready**.
- It may be a scanned PDF, which isn't read.
- Otherwise, try asking with the document's own words.

**Can other people see my uploads?** Not until you share them. Administrators can't read your private documents either.

**Is my data sent anywhere?** Documents stay on this computer. To write an answer, the question and the few passages found for it are sent to Claude (Anthropic). With hosted models, text is also sent to Voyage AI for search.

**What does a question cost?** About 3 US cents with the default model; "not found" answers are free. See [cost](cost.md); administrators see real costs under **Admin → Usage**.

**The page won't load, or a document is stuck on queued.** Run `./scripts/rag status`: every service should be *healthy*. Then `./scripts/rag logs worker`. The [runbook](runbook.md#troubleshooting) lists the common causes and fixes.

**I forgot the demo password.** It is in the `.demo-password` file in the project folder.

---

## Part 4: Screenshots and screen recordings

A script walks through every page and activity in a browser, taking a screenshot at each step and recording a video of each flow. It covers signing in, the library and sharing, asking and checking sources, edge cases, all the admin tabs, and the viewer and dark mode.

**Demo data (no backend needed).** This drives the real web app against its built-in mock API:

```bash
cd frontend
npm install
npx playwright install chromium     # once
npm run capture                     # about a minute
```

The results go to `docs/screenshots/demo/`: 25 numbered PNG screenshots, `videos/*.webm` (one recording per flow, playable in any browser), and a `README.md` gallery with captions. The pages are the real frontend, but the documents, answers and numbers are demo data.

**The running application.** Start it and seed the demo (Part 1), then point the same script at it with an administrator account:

```bash
cd frontend
CAPTURE_URL=http://localhost:8080 CAPTURE_EMAIL=eval-admin@example.com CAPTURE_PASSWORD="$(cat ../.demo-password)" npm run capture
```

In PowerShell, set the variables first: `$env:CAPTURE_URL="http://localhost:8080"`, `$env:CAPTURE_EMAIL="eval-admin@example.com"`, `$env:CAPTURE_PASSWORD=(Get-Content ..\.demo-password)`, then run `npm run capture`.

The results go to `docs/screenshots/live/`. Every answer, citation and figure in them comes from the real system. Set `CAPTURE_QUESTION` to ask something else. The upload and model-failure steps run only in demo mode, because they would change real data or need a staged failure.

