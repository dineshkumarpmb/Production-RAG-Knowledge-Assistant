import { expect, test, type Page } from "@playwright/test";
import { mockApi, QUOTE } from "./mock-api";

async function signIn(page: Page) {
  await page.goto("/login");
  await page.getByLabel("Email").fill("alice@acme.test");
  await page.getByLabel("Password").fill("correct horse battery");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(/\/chat$/);
}

async function uploadPolicy(page: Page) {
  await page.getByRole("link", { name: "Library" }).click();
  await page.getByTestId("file-input").setInputFiles("e2e/fixtures/travel-policy.pdf");
  await expect(page.getByRole("list", { name: "Uploads" })).toContainText("uploaded");
  // The badge moves from "parsing" to "ready" by polling, without a reload.
  await expect(page.getByText("ready", { exact: true })).toBeVisible({ timeout: 10_000 });
  await expect(page.getByRole("link", { name: "Travel Policy" })).toBeVisible();
}

test("signed-out visitors are sent to sign in; a wrong password shows the error", async ({ page }) => {
  await mockApi(page);
  await page.goto("/library");
  await expect(page).toHaveURL(/\/login$/);
  await page.getByLabel("Email").fill("alice@acme.test");
  await page.getByLabel("Password").fill("wrong password!!");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toContainText("Incorrect email or password.");
});

test("upload, ask, and open the cited page from the citation", async ({ page }) => {
  test.slow(); // renders a PDF: slow on a small machine running several browsers
  await mockApi(page);
  await signIn(page);
  await uploadPolicy(page);

  await page.getByRole("link", { name: "Chat" }).click();
  await page.getByLabel("Question").fill("What is the hotel limit in Paris?");
  await page.keyboard.press("Enter");

  // The streamed answer, with its citation chip, replaced by the stored message.
  await expect(page.getByText("Other cities use the standard rate.")).toBeVisible();
  await expect(page).toHaveURL(/\/chat\/[0-9a-f-]+$/);
  const chip = page.getByRole("link", { name: /Source 1: Travel Policy, p\. 2/ });
  await expect(chip).toBeVisible();
  await expect(page.getByRole("link", { name: "What is the hotel limit in Paris?" })).toBeVisible(); // sidebar title
  await expect(page.getByText(/Results were not reranked/)).toBeVisible(); // degraded notice

  // Hover shows the quote.
  await chip.hover();
  await expect(page.getByRole("tooltip")).toContainText(QUOTE);

  // Details drawer: rewritten query, sources, cost and latency.
  await page.getByRole("button", { name: /Details/ }).click();
  const details = page.getByTestId("answer-details");
  await expect(details).toContainText("Searched for: “hotel limit Paris”");
  await expect(details).toContainText("claude-opus-5-5");
  await expect(details).toContainText("$0.0085");
  await expect(details).toContainText("first token 0.64 s");

  // The citation opens the PDF at page 2 with the quote highlighted.
  await chip.click();
  await expect(page).toHaveURL(/\/documents\/[^?]+\?page=2$/);
  await expect(page.getByText("Page 2 of 2")).toBeVisible({ timeout: 15_000 });
  await expect(page.locator(".react-pdf__Page canvas")).toBeVisible({ timeout: 45_000 }); // pdf.js is CPU-heavy when browsers run in parallel
  await expect(page.locator(".react-pdf__Page__textContent mark").first()).toContainText("capped at EUR 200", { timeout: 15_000 });

  // Back returns to the conversation.
  await page.getByRole("button", { name: "← Back" }).click();
  await expect(page.getByText("Other cities use the standard rate.")).toBeVisible();
});

test("a question with no evidence shows the not-found state", async ({ page }) => {
  await mockApi(page, { answer: "not_found" });
  await signIn(page);
  await page.getByLabel("Question").fill("Who won the 1998 World Cup?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText("Not found in your documents")).toBeVisible();
});

test("a model failure keeps the partial answer and offers a retry", async ({ page }) => {
  const api = await mockApi(page, { answer: "error" });
  await signIn(page);
  await uploadPolicy(page);
  await page.getByRole("link", { name: "Chat" }).click();
  await page.getByLabel("Question").fill("What is the hotel limit?");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("alert")).toContainText("The answer model is unavailable right now.");
  await expect(page.getByRole("alert")).toContainText("incomplete");

  api.state.answer = "cited";
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByText("Other cities use the standard rate.")).toBeVisible();
  expect(api.state.asked).toBe(2);
});

test("viewers cannot upload and do not see admin", async ({ page }) => {
  await mockApi(page, { role: "viewer" });
  await signIn(page);
  await expect(page.getByRole("link", { name: "Admin" })).toHaveCount(0);
  await page.getByRole("link", { name: "Library" }).click();
  await expect(page.getByText(/Viewers can read and ask questions/)).toBeVisible();
  await expect(page.getByTestId("file-input")).toHaveCount(0);
});

test("admins see evaluation runs on the admin page", async ({ page }) => {
  await mockApi(page, { role: "admin" });
  await signIn(page);
  await page.getByRole("link", { name: "Admin" }).click();
  await page.getByRole("tab", { name: "Evaluation" }).click();
  await expect(page.getByText("claude-opus-5-5")).toBeVisible();
  await expect(page.getByRole("cell", { name: "82.0%" })).toBeVisible(); // correctness score
  await expect(page.getByRole("cell", { name: "hybrid+rerank" })).toBeVisible();
  await expect(page.getByRole("cell", { name: "90.0%" }).first()).toBeVisible();
});

test("admin sees spend per day, response times and the budget alarm", async ({ page }) => {
  await mockApi(page, { role: "admin" });
  await signIn(page);
  await page.getByRole("link", { name: "Admin" }).click();
  await page.getByRole("tab", { name: "Usage" }).click();
  await expect(page.getByRole("alert")).toContainText("Over today");
  await expect(page.getByRole("img", { name: "Spend per day" })).toBeVisible();
  await expect(page.getByRole("cell", { name: "Complete answer" })).toBeVisible();
  await expect(page.getByRole("cell", { name: "9.1 s" })).toBeVisible();
  await page.getByRole("button", { name: "Show as table" }).click();
  await expect(page.getByRole("cell", { name: "alice@example.com" })).toBeVisible();
});
