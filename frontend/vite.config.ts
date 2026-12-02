/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

// The browser calls `/api/...`; Vite forwards it to the FastAPI server, so the app and the API
// share an origin in development (no CORS, and SSE streams pass straight through).
const apiTarget = process.env.API_URL ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // react-pdf is only imported lazily; pre-bundle it so the dev server doesn't re-optimise
  // (and reload the page) the first time a document is opened.
  optimizeDeps: { include: ["react-pdf"] },
  build: { chunkSizeWarningLimit: 700 }, // pdf.js (~650 kB) is its own lazily loaded chunk
  server: {
    port: 5173,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
