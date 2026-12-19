// Saves numbered screenshots and per-flow recordings, and writes an index page with captions.

import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Page, TestInfo } from "@playwright/test";

export const LIVE = !!process.env.CAPTURE_URL;
const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
export const OUT = join(ROOT, "docs", "screenshots", LIVE ? "live" : "demo");
const shots: { file: string; title: string; caption: string; flow: string }[] = [];
let n = 0;

export function resetOutput() {
  // Retries: on Windows a just-viewed screenshot can be locked for a moment.
  if (existsSync(OUT)) rmSync(OUT, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 });
  mkdirSync(join(OUT, "videos"), { recursive: true });
}

/** A full-window screenshot, numbered in the order taken. */
export async function shot(page: Page, flow: string, name: string, title: string, caption: string, fullPage = false) {
  await page.waitForTimeout(250); // let transitions settle
  const file = `${String(++n).padStart(2, "0")}-${name}.png`;
  await page.screenshot({ path: join(OUT, file), fullPage });
  shots.push({ file, title, caption, flow });
}

/** Keep the flow's recording as videos/<flow>.webm. */
export async function keepVideo(page: Page, info: TestInfo, flow: string) {
  const video = page.video();
  await page.close();
  if (!video) return;
  const path = await video.path();
  if (existsSync(path)) copyFileSync(path, join(OUT, "videos", `${flow}.webm`));
  void info;
}

export function writeIndex() {
  const videos = existsSync(join(OUT, "videos")) ? readdirSync(join(OUT, "videos")).sort() : [];
  const flows = [...new Set(shots.map((s) => s.flow))];
  const lines = [
    `# Screenshots: ${LIVE ? "the running application" : "demo data"}`,
    "",
    LIVE
      ? `Captured from ${process.env.CAPTURE_URL} on ${new Date().toISOString().slice(0, 10)} by \`npm run capture\` (frontend/capture/).`
      : "Captured by `npm run capture` (frontend/capture/) from the real web app running against its mock API " +
        "(frontend/e2e/mock-api.ts), which returns the same data shapes as the backend. The pages and behaviour are " +
        "the real frontend; the documents, answers and figures are **demo data**, not output of the AI pipeline. " +
        "For pictures of the running system, run the same command with `CAPTURE_URL` (see the user guide).",
    "",
    `Recordings of each flow (WebM, plays in any browser): ${videos.map((v) => `[${v.replace(".webm", "")}](videos/${v})`).join(", ") || "none"}.`,
    "",
  ];
  for (const flow of flows) {
    lines.push(`## ${flow}`, "");
    for (const s of shots.filter((x) => x.flow === flow)) {
      lines.push(`### ${s.file.slice(0, 2)}. ${s.title}`, "", s.caption, "", `![${s.title}](${s.file})`, "");
    }
  }
  writeFileSync(join(OUT, "README.md"), lines.join("\n"), "utf-8");
}
