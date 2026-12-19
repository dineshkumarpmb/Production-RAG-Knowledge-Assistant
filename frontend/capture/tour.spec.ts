// A guided tour of every page and activity, saved as screenshots and recordings
// (see playwright.capture.config.ts for how to run it).
//
// Demo mode (default) drives the real web app against the mock API with demo data.
// Live mode (CAPTURE_URL) drives a running deployment with a real account; it skips the
// moments only the mock can stage on purpose (a model failure).

import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { mockApi, QUOTE } from "../e2e/mock-api";
import { keepVideo, LIVE, resetOutput, shot, writeIndex } from "./shots";

const EMAIL = process.env.CAPTURE_EMAIL ?? "alice@acme.test";
const PASSWORD = process.env.CAPTURE_PASSWORD ?? "correct horse battery";
const QUESTION = process.env.CAPTURE_QUESTION ?? "What is the hotel limit in Paris?";
const UNANSWERABLE = "Who won the 1998 football World Cup?";

test.beforeAll(() => resetOutput());
test.afterAll(() => writeIndex());

async function signIn(page: Page) {
  await page.goto("/login");
  await page.getByLabel("Email").fill(EMAIL);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(/\/chat/, { timeout: 20_000 });
}

async function ask(page: Page, question: string) {
  await page.getByLabel("Question").fill(question);
  await page.keyboard.press("Enter");
}

/** Wait until the answer has finished streaming (the Ask button is back). */
async function answered(page: Page) {
  await expect(page.getByRole("button", { name: "Ask" })).toBeVisible({ timeout: 120_000 });
  await page.waitForTimeout(400);
}

test("1 Signing in", async ({ page }, info) => {
  if (!LIVE) await mockApi(page, { role: "admin", demo: true });
  await page.goto("/login");
  await shot(page, "1 Signing in", "sign-in", "Sign-in page", "Everyone signs in with their email and password. New organisations start from **Create one**.");
  await page.getByLabel("Email").fill(EMAIL);
  await page.getByLabel("Password").fill("not-the-password");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  await shot(page, "1 Signing in", "sign-in-error", "Wrong password", "A wrong password is refused with a clear message (sign-in attempts are rate-limited).");
  await page.goto("/register");
  await shot(page, "1 Signing in", "create-organisation", "Create an organisation", "The first person creates the organisation and becomes its administrator.");
  await keepVideo(page, info, "1-signing-in");
});

test("2 Library and sharing", async ({ page }, info) => {
  if (!LIVE) await mockApi(page, { role: "admin", demo: true });
  await signIn(page);
  await shot(page, "2 Library and sharing", "chat-start", "Home: the chat", "After signing in: conversations on the left, the question box at the bottom.");
  await page.getByRole("link", { name: "Library" }).click();
  await expect(page.getByRole("table")).toBeVisible({ timeout: 20_000 });
  await shot(page, "2 Library and sharing", "library", "Library",
    "Every document the user can read, with its status, size and who can find it. Visible here: ready documents (PDF, Markdown, Word), " +
    "a mostly scanned PDF, a near-duplicate awaiting a decision (**Replace old** / **Keep both**), and a failed upload with its reason and **Retry**.");

  if (!LIVE) {
    const pdf = readFileSync(new URL("../e2e/fixtures/travel-policy.pdf", import.meta.url));
    await page.getByTestId("file-input").setInputFiles({ name: "remote-work-policy.pdf", mimeType: "application/pdf", buffer: pdf });
    await expect(page.getByRole("list", { name: "Uploads" })).toContainText("uploaded");
    await shot(page, "2 Library and sharing", "upload-processing", "Uploading", "Drop files or choose them; each is checked, then processed in the background. The status updates by itself.");
    await expect(page.getByRole("link", { name: "Remote Work Policy" })).toBeVisible({ timeout: 15_000 });
    await shot(page, "2 Library and sharing", "upload-ready", "Ready to use", "Once **ready**, the document is searchable and can be cited in answers. New documents are private to the uploader.");
  }

  const share = page.getByRole("button", { name: "Share" }).first();
  if (await share.isVisible()) {
    await share.click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await expect(dialog.getByText("Who can find it")).toBeVisible({ timeout: 15_000 });
    await shot(page, "2 Library and sharing", "share-dialog", "Sharing a document",
      "Choose who can find it: only the owner plus chosen people and groups, or everyone in the organisation.");
    if (!LIVE) {
      await dialog.getByLabel("Share with").selectOption({ label: "Finance" });
      await dialog.getByRole("button", { name: "Share" }).click();
      await expect(dialog.getByText("(group)")).toBeVisible();
      await shot(page, "2 Library and sharing", "shared-with-group", "Shared with a group",
        "Shared with the Finance group (**can read** or **can reprocess**). Access changes apply immediately everywhere, including old answers.");
    }
    await page.keyboard.press("Escape");
  }
  await keepVideo(page, info, "2-library-and-sharing");
});

test("3 Asking a question", async ({ page }, info) => {
  if (!LIVE) await mockApi(page, { role: "admin", demo: true });
  await signIn(page);
  await page.getByLabel("Question").fill(QUESTION);
  await shot(page, "3 Asking a question", "question", "Asking", "Type a question and press Enter. Shift+Enter adds a line.");
  await page.keyboard.press("Enter");
  await answered(page);
  await shot(page, "3 Asking a question", "answer", "A cited answer",
    "The answer streams in with numbered citations after the sentences they support. Notes under an answer flag anything unusual, " +
    "such as part of the search being unavailable.");

  const chip = page.getByRole("link", { name: /^Source \d/ }).first();
  if (await chip.isVisible()) {
    await chip.hover();
    await expect(page.getByRole("tooltip")).toBeVisible();
    await shot(page, "3 Asking a question", "citation-preview", "Citation preview", "Hovering a citation shows the document, page, heading and the quoted text.");
  }

  await page.getByRole("button", { name: /Details/ }).first().click();
  await expect(page.getByTestId("answer-details")).toBeVisible();
  await shot(page, "3 Asking a question", "answer-details", "How the answer was made",
    "**Details**: the search query used, the passages given to the model and their scores, model, tokens, cost, timings and a request ID.", true);

  if (await chip.isVisible()) {
    await chip.click();
    await expect(page).toHaveURL(/\/documents\//);
    await expect(page.locator(".react-pdf__Page canvas, .whitespace-pre-wrap").first()).toBeVisible({ timeout: 60_000 });
    if (!LIVE) await expect(page.locator(".react-pdf__Page__textContent mark").first()).toContainText("capped at EUR 200", { timeout: 20_000 });
    await shot(page, "3 Asking a question", "source-highlighted", "The cited source",
      "Clicking a citation opens the document at the cited page with the quoted text highlighted. **Download** gets the original.");
    await page.getByRole("button", { name: "← Back" }).click();
  }

  await ask(page, UNANSWERABLE);
  if (!LIVE) {
    // The demo answers every question from the travel policy; show the not-found state in flow 4.
  } else {
    await answered(page);
    await shot(page, "3 Asking a question", "not-found", "Not in the documents", "A question the documents can't answer gets **Not found in your documents**, without a guess and without calling the model.");
  }
  await keepVideo(page, info, "3-asking-a-question");
});

test("4 Edge cases", async ({ page }, info) => {
  test.skip(LIVE, "staged with the mock API");
  const api = await mockApi(page, { role: "admin", demo: true, answer: "not_found" });
  await signIn(page);
  await ask(page, UNANSWERABLE);
  await expect(page.getByText("Not found in your documents")).toBeVisible();
  await answered(page);
  await shot(page, "4 Edge cases", "not-found", "Not in the documents",
    "A question the documents can't answer gets **Not found in your documents**: no guess, and no call to the model.");

  api.state.answer = "error";
  await page.getByRole("button", { name: "New chat" }).click();
  await ask(page, QUESTION);
  await expect(page.getByRole("alert")).toBeVisible();
  await shot(page, "4 Edge cases", "model-error", "When the AI service fails",
    "If the model fails mid-answer, the partial text is kept, marked incomplete, and **Try again** asks once more.");
  api.state.answer = "cited";
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByText(QUOTE).first()).toBeVisible();
  await answered(page);
  await shot(page, "4 Edge cases", "retried", "After Try again", "The retried question answered normally; both turns stay in the conversation.");
  await keepVideo(page, info, "4-edge-cases");
});

test("5 Administration", async ({ page }, info) => {
  if (!LIVE) await mockApi(page, { role: "admin", demo: true });
  await signIn(page);
  const admin = page.getByRole("link", { name: "Admin" });
  test.skip(!(await admin.isVisible()), "the capture account is not an administrator");
  await admin.click();
  const tabs: [string, string, string, string][] = [
    ["Users", "admin-users", "Users", "Add people with a role (viewer, editor, admin), change roles, deactivate or reactivate. Changes apply at once."],
    ["Groups", "admin-groups", "Groups", "Groups such as Finance: add or remove members, and share documents with the whole group."],
    ["Usage", "admin-usage", "Usage and spend", "Questions and spend per day, per person and per model, cost per question, response times, and today's spend against the daily budget."],
    ["Ingestion", "admin-ingestion", "Ingestion report", "Documents by status, pages, chunks, duplicates and the cost of embedding."],
    ["Evaluation", "admin-evaluation", "Evaluation runs", "Quality results recorded by the evaluation tools: answer correctness, groundedness, citations, retrieval recall."],
    ["Audit log", "admin-audit", "Audit log", "Who signed in, uploaded, shared, downloaded, deleted or asked what, and when; filter by action."],
  ];
  for (const [tab, name, title, caption] of tabs) {
    await page.getByRole("tab", { name: tab }).click();
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(500);
    await shot(page, "5 Administration", name, title, caption, true);
  }
  await keepVideo(page, info, "5-administration");
});

test("6 Viewer and dark mode", async ({ browser }, info) => {
  // A viewer: no upload area and no Admin link.
  const context = await browser.newContext({ colorScheme: "dark", recordVideo: { dir: info.outputDir, size: { width: 1440, height: 900 } }, viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  if (!LIVE) await mockApi(page, { role: "viewer", demo: true });
  await signIn(page);
  await ask(page, QUESTION);
  await answered(page);
  await shot(page, "6 Viewer and dark mode", "dark-chat", "Dark mode", "The app follows the system's light or dark setting.");
  await page.getByRole("link", { name: "Library" }).click();
  await expect(page.getByRole("table")).toBeVisible({ timeout: 20_000 });
  await shot(page, "6 Viewer and dark mode", "viewer-library", "As a viewer",
    LIVE ? "The library as the capture account sees it." : "Viewers read and ask, but see no upload area and no Admin link.");
  await keepVideo(page, info, "6-viewer-and-dark-mode");
  await context.close();
});
