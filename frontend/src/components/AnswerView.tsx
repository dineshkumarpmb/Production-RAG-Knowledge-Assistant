import { useState } from "react";
import { Link } from "react-router-dom";
import { chipsFor, currentSpans, partiallyGrounded, segments, type Answer } from "../lib/answer";
import type { Citation, Source } from "../lib/types";
import { Badge, Button, formatUsd } from "./ui";

const DEGRADED: Record<string, string> = {
  vector_unavailable: "Searched by keyword only: the embedding model was unavailable.",
  rerank_unavailable: "Results were not reranked: the reranker was unavailable.",
  rewrite_unavailable: "The follow-up question was searched as asked: rewriting it failed.",
};

/** Where a citation or source opens: the document at its first page, highlighting the quote. */
function sourceLink(ref: Citation | Source, quote?: string) {
  const page = ref.page_start ?? 1;
  return {
    to: `/documents/${ref.document_id}?page=${page}`,
    state: { highlight: quote ?? null, pageStart: page, pageEnd: ref.page_end ?? page },
  };
}

function pages(ref: { page_start?: number; page_end?: number }): string {
  if (ref.page_start == null) return "";
  return ref.page_end && ref.page_end !== ref.page_start ? `pp. ${ref.page_start}–${ref.page_end}` : `p. ${ref.page_start}`;
}

function CitationChip({ group }: { group: Citation[] }) {
  const first = group[0]!;
  if (first.redacted) {
    return (
      <span
        title={first.reason ?? "You no longer have access to this document."}
        className="mx-0.5 inline-flex h-5 items-center rounded bg-raised px-1.5 align-text-top text-[11px] text-muted"
      >
        🔒
      </span>
    );
  }
  const link = sourceLink(first, first.cited_text);
  return (
    <span className="group relative inline-block align-text-top">
      <Link
        {...link}
        aria-label={`Source ${first.source}: ${first.document_title || first.filename}, ${pages(first)}`}
        className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded bg-accent-soft px-1 text-[11px] font-semibold text-accent hover:bg-accent hover:text-accent-fg"
      >
        {first.source}
      </Link>
      <span
        role="tooltip"
        className="pointer-events-none invisible absolute bottom-full left-1/2 z-20 mb-1 w-72 -translate-x-1/2 rounded-md border border-line bg-surface p-3 text-left text-xs leading-relaxed text-fg opacity-0 shadow-lg transition group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100"
      >
        <span className="block font-semibold">{first.document_title || first.filename}</span>
        <span className="mb-1 block text-muted">
          {pages(first)}
          {first.heading_path && first.heading_path.length > 0 && ` · ${first.heading_path.join(" › ")}`}
        </span>
        {group.map((c, i) => (
          <span key={i} className="mt-1 line-clamp-4 block border-l-2 border-accent pl-2 italic">
            {c.cited_text}
          </span>
        ))}
      </span>
    </span>
  );
}

function AnswerText({ answer }: { answer: Answer }) {
  const segs = segments(answer.text, currentSpans(answer));
  return (
    <div className="leading-relaxed whitespace-pre-wrap">
      {segs.map((s, i) =>
        s.citations.length === 0 ? (
          <span key={i}>{s.text}</span>
        ) : (
          <span key={i}>
            <span className="decoration-accent/40 underline decoration-1 underline-offset-4">{s.text}</span>
            {chipsFor(s.citations, answer.citations).map((group) => (
              <CitationChip key={group[0]!.source} group={group} />
            ))}
          </span>
        ),
      )}
      {answer.status === "streaming" && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-accent align-text-bottom" aria-hidden />}
    </div>
  );
}

function Notices({ answer }: { answer: Answer }) {
  const m = answer.meta;
  const notes: { tone: "warn" | "bad" | "neutral"; text: string }[] = [];
  for (const d of m.degraded ?? []) notes.push({ tone: "warn", text: DEGRADED[d] ?? `Degraded: ${d}` });
  if (m.truncated) notes.push({ tone: "warn", text: "The answer was cut off at the length limit." });
  if (m.stop_reason === "refusal") notes.push({ tone: "neutral", text: "The model declined to answer this question." });
  if (m.fallback_used) notes.push({ tone: "neutral", text: `Answered by a fallback model (${m.model}).` });
  if (m.cancelled) notes.push({ tone: "neutral", text: "Stopped before the answer finished." });
  if (partiallyGrounded(answer))
    notes.push({ tone: "warn", text: "Partially grounded: much of this answer has no citation. Check the sources." });
  if (notes.length === 0) return null;
  return (
    <ul className="mt-2 space-y-1">
      {notes.map((n) => (
        <li key={n.text}>
          <Badge tone={n.tone}>{n.text}</Badge>
        </li>
      ))}
    </ul>
  );
}

function Details({ answer, question }: { answer: Answer; question: string }) {
  const m = answer.meta;
  const usage = m.usage;
  const cost = (usage?.cost_usd ?? 0) + (m.helper_usage?.cost_usd ?? 0);
  const t = m.timings_ms ?? {};
  const stages: [string, number | undefined][] = [
    ["rewrite", t["rewrite"]],
    ["retrieval", t["retrieval"]],
    ["first token", t["first_token"]],
    ["generation", t["generation"]],
    ["total", t["total"]],
  ];
  return (
    <div className="mt-3 space-y-4 rounded-md border border-line bg-raised/50 p-3 text-xs" data-testid="answer-details">
      {m.search_query && m.search_query !== question && (
        <p>
          <span className="text-muted">Searched for: </span>“{m.search_query}”
        </p>
      )}
      <div>
        <p className="mb-1 font-semibold">Sources given to the model</p>
        {(m.sources ?? []).length === 0 ? (
          <p className="text-muted">None: nothing relevant was found.</p>
        ) : (
          <ol className="space-y-1">
            {(m.sources ?? []).map((s) => (
              <li key={s.source} className="flex gap-2">
                <span className="w-4 shrink-0 text-right font-semibold text-accent">{s.source}</span>
                {s.redacted ? (
                  <span className="text-muted">🔒 {s.reason}</span>
                ) : (
                  <Link {...sourceLink(s)} className="min-w-0 flex-1 truncate hover:underline">
                    {s.document_title || s.filename} <span className="text-muted">{pages(s)}</span>
                    {s.heading_path && s.heading_path.length > 0 && <span className="text-muted"> · {s.heading_path.join(" › ")}</span>}
                  </Link>
                )}
                {s.score != null && <span className="font-mono text-muted">{s.score.toFixed(3)}</span>}
              </li>
            ))}
          </ol>
        )}
      </div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
        <dt className="text-muted">Model</dt>
        <dd>{m.model ?? "– (no model call)"}</dd>
        {m.stop_reason && (
          <>
            <dt className="text-muted">Stop reason</dt>
            <dd>{m.stop_reason}</dd>
          </>
        )}
        {usage && (
          <>
            <dt className="text-muted">Tokens</dt>
            <dd>
              {usage.input_tokens.toLocaleString()} in · {usage.output_tokens.toLocaleString()} out · {usage.cache_read_tokens.toLocaleString()} cache read
            </dd>
          </>
        )}
        <dt className="text-muted">Cost</dt>
        <dd>{formatUsd(cost)}</dd>
        {m.citation_coverage != null && (
          <>
            <dt className="text-muted">Cited</dt>
            <dd>{Math.round(m.citation_coverage * 100)}% of the answer text</dd>
          </>
        )}
        <dt className="text-muted">Latency</dt>
        <dd className="flex flex-wrap gap-x-3">
          {stages
            .filter(([, v]) => v != null)
            .map(([k, v]) => (
              <span key={k}>
                {k} <span className="font-mono">{(v! / 1000).toFixed(2)} s</span>
              </span>
            ))}
        </dd>
        {m.request_id && (
          <>
            <dt className="text-muted">Request</dt>
            <dd className="font-mono">{m.request_id}</dd>
          </>
        )}
      </dl>
    </div>
  );
}

export function AnswerView({
  answer,
  question,
  onRetry,
}: {
  answer: Answer;
  question: string;
  onRetry?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const waiting = answer.status === "streaming" && answer.text === "";
  const sources = answer.meta.sources;

  return (
    <article className="text-[15px]" aria-busy={answer.status === "streaming"}>
      {waiting && (
        <p className="flex items-center gap-2 text-sm text-muted">
          <span className="size-2 animate-pulse rounded-full bg-accent" />
          {sources === undefined ? "Searching your documents…" : `Reading ${sources.length} passage${sources.length === 1 ? "" : "s"}…`}
        </p>
      )}

      {answer.meta.not_found ? (
        <div className="rounded-md border border-line bg-raised px-3 py-2">
          <p className="font-medium">Not found in your documents</p>
          <p className="text-sm text-muted">
            {answer.text || "Nothing in the documents you can access answers this."} Try other words, or check the document is uploaded and shared with you.
          </p>
        </div>
      ) : (
        answer.text && <AnswerText answer={answer} />
      )}

      {answer.status === "error" && answer.error && (
        <div role="alert" className="mt-2 flex flex-wrap items-center gap-2 rounded-md bg-bad-soft px-3 py-2 text-sm text-bad">
          <span>
            {answer.error.message}
            {answer.error.partial && " The answer above is incomplete."}
          </span>
          {onRetry && answer.error.retryable && (
            <Button variant="secondary" onClick={onRetry}>
              Try again
            </Button>
          )}
        </div>
      )}

      <Notices answer={answer} />

      {answer.status !== "streaming" && (
        <Button variant="ghost" className="mt-1 -ml-3 text-xs text-muted" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Hide details" : "Details"}
          {sources && sources.length > 0 && ` · ${sources.length} source${sources.length === 1 ? "" : "s"}`}
          {answer.meta.timings_ms?.["total"] != null && ` · ${(answer.meta.timings_ms["total"] / 1000).toFixed(1)} s`}
        </Button>
      )}
      {open && <Details answer={answer} question={question} />}
    </article>
  );
}
