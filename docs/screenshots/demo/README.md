# Screenshots: demo data

Captured by `npm run capture` (frontend/capture/) from the real web app running against its mock API (frontend/e2e/mock-api.ts), which returns the same data shapes as the backend. The pages and behaviour are the real frontend; the documents, answers and figures are **demo data**, not output of the AI pipeline. For pictures of the running system, run the same command with `CAPTURE_URL` (see the user guide).

Recordings of each flow (WebM, plays in any browser): [1-signing-in](videos/1-signing-in.webm), [2-library-and-sharing](videos/2-library-and-sharing.webm), [3-asking-a-question](videos/3-asking-a-question.webm), [4-edge-cases](videos/4-edge-cases.webm), [5-administration](videos/5-administration.webm), [6-viewer-and-dark-mode](videos/6-viewer-and-dark-mode.webm).

## 1 Signing in

### 01. Sign-in page

Everyone signs in with their email and password. New organisations start from **Create one**.

![Sign-in page](01-sign-in.png)

### 02. Wrong password

A wrong password is refused with a clear message (sign-in attempts are rate-limited).

![Wrong password](02-sign-in-error.png)

### 03. Create an organisation

The first person creates the organisation and becomes its administrator.

![Create an organisation](03-create-organisation.png)

## 2 Library and sharing

### 04. Home: the chat

After signing in: conversations on the left, the question box at the bottom.

![Home: the chat](04-chat-start.png)

### 05. Library

Every document the user can read, with its status, size and who can find it. Visible here: ready documents (PDF, Markdown, Word), a mostly scanned PDF, a near-duplicate awaiting a decision (**Replace old** / **Keep both**), and a failed upload with its reason and **Retry**.

![Library](05-library.png)

### 06. Uploading

Drop files or choose them; each is checked, then processed in the background. The status updates by itself.

![Uploading](06-upload-processing.png)

### 07. Ready to use

Once **ready**, the document is searchable and can be cited in answers. New documents are private to the uploader.

![Ready to use](07-upload-ready.png)

### 08. Sharing a document

Choose who can find it: only the owner plus chosen people and groups, or everyone in the organisation.

![Sharing a document](08-share-dialog.png)

### 09. Shared with a group

Shared with the Finance group (**can read** or **can reprocess**). Access changes apply immediately everywhere, including old answers.

![Shared with a group](09-shared-with-group.png)

## 3 Asking a question

### 10. Asking

Type a question and press Enter. Shift+Enter adds a line.

![Asking](10-question.png)

### 11. A cited answer

The answer streams in with numbered citations after the sentences they support. Notes under an answer flag anything unusual, such as part of the search being unavailable.

![A cited answer](11-answer.png)

### 12. Citation preview

Hovering a citation shows the document, page, heading and the quoted text.

![Citation preview](12-citation-preview.png)

### 13. How the answer was made

**Details**: the search query used, the passages given to the model and their scores, model, tokens, cost, timings and a request ID.

![How the answer was made](13-answer-details.png)

### 14. The cited source

Clicking a citation opens the document at the cited page with the quoted text highlighted. **Download** gets the original.

![The cited source](14-source-highlighted.png)

## 4 Edge cases

### 15. Not in the documents

A question the documents can't answer gets **Not found in your documents**: no guess, and no call to the model.

![Not in the documents](15-not-found.png)

### 16. When the AI service fails

If the model fails mid-answer, the partial text is kept, marked incomplete, and **Try again** asks once more.

![When the AI service fails](16-model-error.png)

### 17. After Try again

The retried question answered normally; both turns stay in the conversation.

![After Try again](17-retried.png)

## 5 Administration

### 18. Users

Add people with a role (viewer, editor, admin), change roles, deactivate or reactivate. Changes apply at once.

![Users](18-admin-users.png)

### 19. Groups

Groups such as Finance: add or remove members, and share documents with the whole group.

![Groups](19-admin-groups.png)

### 20. Usage and spend

Questions and spend per day, per person and per model, cost per question, response times, and today's spend against the daily budget.

![Usage and spend](20-admin-usage.png)

### 21. Ingestion report

Documents by status, pages, chunks, duplicates and the cost of embedding.

![Ingestion report](21-admin-ingestion.png)

### 22. Evaluation runs

Quality results recorded by the evaluation tools: answer correctness, groundedness, citations, retrieval recall.

![Evaluation runs](22-admin-evaluation.png)

### 23. Audit log

Who signed in, uploaded, shared, downloaded, deleted or asked what, and when; filter by action.

![Audit log](23-admin-audit.png)

## 6 Viewer and dark mode

### 24. Dark mode

The app follows the system's light or dark setting.

![Dark mode](24-dark-chat.png)

### 25. As a viewer

Viewers read and ask, but see no upload area and no Admin link.

![As a viewer](25-viewer-library.png)
