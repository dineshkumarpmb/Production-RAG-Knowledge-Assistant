import { describe, expect, it } from "vitest";
import {
  answerFromMessage,
  applyEvent,
  chipsFor,
  currentSpans,
  emptyAnswer,
  segments,
} from "./answer";
import type { AnswerEvent, Citation } from "./types";

const cite = (source: number, text = "quoted"): Citation => ({
  source,
  document_id: "d1",
  document_title: "Travel policy",
  filename: "travel.pdf",
  page_start: 3,
  page_end: 3,
  heading_path: [],
  chunk_ids: ["c1"],
  cited_text: text,
});

function run(events: AnswerEvent[]) {
  return events.reduce(applyEvent, emptyAnswer());
}

describe("applyEvent", () => {
  it("streams text and derives cited spans from citation marks", () => {
    const a = run([
      { event: "sources", data: { sources: [], not_found: false, degraded: [], search_query: "q" } },
      { event: "delta", data: { text: "Intro. " } },
      { event: "citation", data: { ...cite(2), index: 0, span_start: 7 } },
      { event: "delta", data: { text: "Hotels cost 200." } },
    ]);
    expect(a.text).toBe("Intro. Hotels cost 200.");
    expect(currentSpans(a)).toEqual([{ start: 7, end: 23, citations: [0] }]);
    expect(a.meta.search_query).toBe("q");
    expect(a.status).toBe("streaming");
  });

  it("reset discards the partial answer", () => {
    const a = run([
      { event: "delta", data: { text: "partial" } },
      { event: "citation", data: { ...cite(1), index: 0, span_start: 0 } },
      { event: "reset", data: { reason: "fallback", model: "claude-sonnet-5-5" } },
      { event: "delta", data: { text: "fresh" } },
    ]);
    expect(a.text).toBe("fresh");
    expect(a.citations).toEqual([]);
    expect(currentSpans(a)).toEqual([]);
  });

  it("done replaces streamed state with the final spans and metadata", () => {
    const a = run([
      { event: "delta", data: { text: "x" } },
      {
        event: "done",
        data: {
          text: "Final answer",
          citations: [cite(1)],
          spans: [{ start: 0, end: 5, citations: [0] }],
          message_id: "m1",
          model: "claude-opus-5-5",
          citation_coverage: 0.4,
        },
      },
    ]);
    expect(a.status).toBe("done");
    expect(a.text).toBe("Final answer");
    expect(a.meta.model).toBe("claude-opus-5-5");
    expect(currentSpans(a)).toEqual([{ start: 0, end: 5, citations: [0] }]);
  });

  it("error keeps the partial text", () => {
    const a = run([
      { event: "delta", data: { text: "half" } },
      {
        event: "error",
        data: { code: "llm_unavailable", message: "down", retryable: true, partial: true, request_id: "r" },
      },
    ]);
    expect(a.status).toBe("error");
    expect(a.text).toBe("half");
  });
});

describe("segments", () => {
  it("covers every character exactly once, clamping overlaps", () => {
    const text = "abcdefghij";
    const segs = segments(text, [
      { start: 2, end: 5, citations: [0] },
      { start: 4, end: 7, citations: [1] },
      { start: 9, end: 50, citations: [2] },
    ]);
    expect(segs.map((s) => s.text).join("")).toBe(text);
    expect(segs).toEqual([
      { text: "ab", citations: [] },
      { text: "cde", citations: [0] },
      { text: "fg", citations: [1] },
      { text: "hi", citations: [] },
      { text: "j", citations: [2] },
    ]);
  });
});

describe("chipsFor", () => {
  it("groups citations of the same passage into one chip", () => {
    const chips = chipsFor([0, 1, 2], [cite(1, "a"), cite(2, "b"), cite(1, "c")]);
    expect(chips.map((c) => c.map((x) => x.cited_text))).toEqual([["a", "c"], ["b"]]);
  });
});

describe("answerFromMessage", () => {
  it("treats a cancelled answer as done, a failed one as an error", () => {
    const base = { id: "m", role: "assistant" as const, content: "t", citations: [], created_at: "" };
    expect(answerFromMessage({ ...base, metadata: { error: "client_disconnected" } }).status).toBe("done");
    expect(answerFromMessage({ ...base, metadata: { error: "llm_unavailable" } }).status).toBe("error");
  });
});
