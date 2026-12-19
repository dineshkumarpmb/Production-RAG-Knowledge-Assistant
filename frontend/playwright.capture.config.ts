import { defineConfig } from "@playwright/test";

// Screenshots and screen recordings of every page and activity (capture/tour.spec.ts).
//
//   npm run capture                     # demo data (mocked API): docs/screenshots/demo/
//   CAPTURE_URL=http://localhost:8080 CAPTURE_EMAIL=eval-admin@example.com \
//   CAPTURE_PASSWORD=... npm run capture  # the running application: docs/screenshots/live/
//
// Not part of `npm run e2e`: these are pictures, not tests.
const live = process.env.CAPTURE_URL;
const PORT = 5175;

export default defineConfig({
  testDir: "capture",
  timeout: 180_000,
  workers: 1, // one flow at a time: steadier recordings on a small machine
  reporter: "list",
  outputDir: "test-results/capture",
  use: {
    baseURL: live ?? `http://localhost:${PORT}`,
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 1,
    colorScheme: "light",
    video: { mode: "on", size: { width: 1440, height: 900 } },
    launchOptions: { slowMo: 120 }, // watchable recordings
  },
  webServer: live
    ? undefined
    : { command: `npx vite --port ${PORT} --strictPort`, url: `http://localhost:${PORT}`, reuseExistingServer: true },
});
