// Server-Sent Events over fetch(). EventSource can't send an Authorization header or a POST
// body, so the answer stream is read from a fetch() response instead.

import { apiFetch } from "./api";
import type { AnswerEvent } from "./types";

export interface RawEvent {
  event: string;
  data: string;
}

/**
 * Incremental SSE parser (WHATWG rules that matter here): events end at a blank line, `data:`
 * lines are joined with "\n", lines starting with ":" are comments (sse-starlette's pings),
 * and CRLF / CR / LF are all line endings. Feed it chunks as they arrive.
 */
export class SseParser {
  private buffer = "";
  private event = "";
  private data: string[] = [];

  push(chunk: string): RawEvent[] {
    this.buffer += chunk;
    const out: RawEvent[] = [];
    for (;;) {
      const match = /\r\n|\r|\n/.exec(this.buffer);
      if (!match) break;
      // A lone "\r" at the end of the buffer may be the first half of "\r\n": wait for more.
      if (match[0] === "\r" && match.index === this.buffer.length - 1) break;
      const line = this.buffer.slice(0, match.index);
      this.buffer = this.buffer.slice(match.index + match[0].length);
      const event = this.line(line);
      if (event) out.push(event);
    }
    return out;
  }

  private line(line: string): RawEvent | null {
    if (line === "") {
      if (this.data.length === 0) {
        this.event = "";
        return null;
      }
      const event = { event: this.event || "message", data: this.data.join("\n") };
      this.event = "";
      this.data = [];
      return event;
    }
    if (line.startsWith(":")) return null;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") this.event = value;
    else if (field === "data") this.data.push(value);
    return null;
  }
}

const KNOWN = new Set(["sources", "delta", "citation", "reset", "done", "error"]);

/**
 * Ask a question and yield the answer's events as they stream. Abort with `signal` (the Stop
 * button): the server then cancels the Claude stream and saves the partial answer.
 */
export async function* streamAnswer(
  conversationId: string,
  content: string,
  signal: AbortSignal,
  onOpen?: () => void, // the server accepted the question (and stored it)
): AsyncGenerator<AnswerEvent> {
  const response = await apiFetch(`/chat/${conversationId}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ content }),
    signal,
  });
  if (!response.body) throw new Error("The browser did not expose the response stream.");
  onOpen?.();

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = new SseParser();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      for (const raw of parser.push(value)) {
        if (!KNOWN.has(raw.event)) continue;
        yield { event: raw.event, data: JSON.parse(raw.data) } as AnswerEvent;
      }
    }
  } finally {
    reader.releaseLock();
  }
}
