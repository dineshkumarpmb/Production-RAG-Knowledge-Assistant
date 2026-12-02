// One assistant answer, either streaming in or loaded from history, in a single shape so the
// same component renders both.

import type {
  AnswerEvent,
  AnswerMetadata,
  Citation,
  ErrorEvent,
  MessageOut,
  Span,
} from "./types";

export interface Answer {
  text: string;
  citations: Citation[]; // by citation index (what Span.citations point at)
  spans: Span[];
  meta: AnswerMetadata;
  status: "streaming" | "done" | "error";
  error: ErrorEvent | null;
  /** While streaming: where each cited span starts -> citation indices. Replaced by `spans`. */
  marks: Record<number, number[]>;
}

export const emptyAnswer = (): Answer => ({
  text: "",
  citations: [],
  spans: [],
  meta: {},
  status: "streaming",
  error: null,
  marks: {},
});

export function answerFromMessage(m: MessageOut): Answer {
  const meta = m.metadata ?? {};
  const failed = !!meta.error && meta.error !== "client_disconnected";
  return {
    text: m.content,
    citations: m.citations ?? [],
    spans: meta.spans ?? [],
    meta,
    status: failed ? "error" : "done",
    error: failed
      ? {
          code: meta.error ?? "error",
          message: errorMessage(meta.error ?? ""),
          retryable: true,
          partial: !!m.content,
          request_id: meta.request_id ?? null,
        }
      : null,
    marks: {},
  };
}

function errorMessage(code: string): string {
  switch (code) {
    case "llm_not_configured":
      return "The answer model is not configured (ANTHROPIC_API_KEY is missing).";
    case "llm_rate_limited":
      return "The answer model is busy. Please try again shortly.";
    case "llm_unavailable":
      return "The answer model is unavailable right now.";
    default:
      return "Something went wrong while answering.";
  }
}

export function applyEvent(a: Answer, e: AnswerEvent): Answer {
  switch (e.event) {
    case "sources": {
      const { sources, not_found, degraded, search_query } = e.data;
      return { ...a, meta: { ...a.meta, sources, not_found, degraded, search_query } };
    }
    case "delta":
      return { ...a, text: a.text + e.data.text };
    case "citation": {
      const { index, span_start, ...citation } = e.data;
      const citations = [...a.citations];
      citations[index] = citation;
      const at = a.marks[span_start] ?? [];
      const marks = at.includes(index) ? a.marks : { ...a.marks, [span_start]: [...at, index] };
      return { ...a, citations, marks };
    }
    case "reset": // a refusal or fallback model restarts the answer
      return { ...a, text: "", citations: [], spans: [], marks: {} };
    case "done": {
      const { text, citations, message_id: _id, ...meta } = e.data;
      return {
        ...a,
        text,
        citations,
        spans: meta.spans ?? [],
        meta: { ...a.meta, ...meta },
        status: "done",
        marks: {},
      };
    }
    case "error":
      return { ...a, status: "error", error: e.data };
  }
}

/** Spans to draw: the final ones, or (while streaming) ones derived from citation marks, each
 * running from its start to the next mark or the end of the text so far. */
export function currentSpans(a: Answer): Span[] {
  if (a.spans.length > 0 || Object.keys(a.marks).length === 0) return a.spans;
  const starts = Object.keys(a.marks)
    .map(Number)
    .sort((x, y) => x - y);
  return starts.map((start, i) => ({
    start,
    end: starts[i + 1] ?? a.text.length,
    citations: a.marks[start] ?? [],
  }));
}

export interface Segment {
  text: string;
  citations: number[]; // citation indices; empty = uncited text
}

/** Split the text into uncited and cited stretches. Overlapping or out-of-range spans are
 * clamped so every character appears exactly once. */
export function segments(text: string, spans: Span[]): Segment[] {
  const out: Segment[] = [];
  let pos = 0;
  const sorted = [...spans].sort((x, y) => x.start - y.start);
  for (const span of sorted) {
    const start = Math.max(span.start, pos);
    const end = Math.min(span.end, text.length);
    if (end <= start) continue;
    if (start > pos) out.push({ text: text.slice(pos, start), citations: [] });
    out.push({ text: text.slice(start, end), citations: span.citations });
    pos = end;
  }
  if (pos < text.length) out.push({ text: text.slice(pos), citations: [] });
  return out;
}

/** Citations of a segment, one per source passage (the same passage cited twice in a span is
 * shown once, with all its quoted text). */
export function chipsFor(indices: number[], citations: Citation[]): Citation[][] {
  const bySource = new Map<number, Citation[]>();
  for (const i of indices) {
    const c = citations[i];
    if (!c) continue;
    const list = bySource.get(c.source) ?? [];
    list.push(c);
    bySource.set(c.source, list);
  }
  return [...bySource.values()];
}

/** True when a long answer has little cited text: parts of it may not be grounded. */
export function partiallyGrounded(a: Answer): boolean {
  const coverage = a.meta.citation_coverage;
  return (
    a.status === "done" &&
    !a.meta.not_found &&
    typeof coverage === "number" &&
    coverage < 0.5 &&
    a.text.trim().length > 200
  );
}
