// An in-memory stand-in for the FastAPI backend, installed with page.route(). It returns the
// same shapes as the real API (backend/app/api), so the UI is tested without Postgres, the
// model server or a Claude key. The backend's own tests cover the server side of each call.

import { readFileSync } from "node:fs";
import type { Page, Route } from "@playwright/test";
import type {
  AccessOut,
  AuditOut,
  ConversationDetail,
  DocumentOut,
  GroupOut,
  Me,
  MessageOut,
  Role,
  UserOut,
} from "../src/lib/types";

const PDF = readFileSync(new URL("./fixtures/travel-policy.pdf", import.meta.url));
export const QUOTE = "Hotels in Paris are capped at EUR 200 per night.";

export type AnswerMode = "cited" | "not_found" | "error";

export interface MockOptions {
  role?: Role;
  answer?: AnswerMode;
  /** A lived-in organisation for screenshots: documents in every state, colleagues, groups,
   * sharing, an audit trail and an ingestion report. Off for the behavioural tests. */
  demo?: boolean;
}

const now = () => new Date().toISOString();
let seq = 0;
const uid = () => `00000000-0000-4000-8000-${String(++seq).padStart(12, "0")}`;

export async function mockApi(page: Page, options: MockOptions = {}) {
  const me: Me = {
    id: uid(),
    email: "alice@acme.test",
    role: options.role ?? "editor",
    tenant_id: uid(),
    organisation: "Acme",
    groups: [],
  };
  const docs: DocumentOut[] = [];
  const polls = new Map<string, number>();
  const demo = options.demo ? seedDemo(me) : null;
  if (demo) docs.push(...demo.docs);
  const chats = new Map<string, ConversationDetail>();
  const state = { answer: options.answer ?? "cited", asked: 0 };

  const json = (route: Route, body: unknown, status = 200) =>
    route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });

  await page.route(/\/api\//, async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname.replace(/^\/api/, "");
    const method = req.method();
    const auth = req.headers()["authorization"];

    if (path === "/auth/login" && method === "POST") {
      const form = new URLSearchParams(req.postData() ?? "");
      if (form.get("password") !== "correct horse battery") {
        return json(route, { code: "invalid_credentials", message: "Incorrect email or password.", request_id: "r1" }, 401);
      }
      return json(route, { access_token: "access-1", refresh_token: "refresh-1", token_type: "bearer", expires_in: 900 });
    }
    if (path === "/auth/logout") return route.fulfill({ status: 204 });
    if (path === "/auth/register" && method === "POST") {
      return json(route, { access_token: "access-1", refresh_token: "refresh-1", token_type: "bearer", expires_in: 900 }, 201);
    }
    if (auth !== "Bearer access-1") {
      return json(route, { code: "unauthenticated", message: "Sign in required.", request_id: "r2" }, 401);
    }

    if (path === "/auth/me") return json(route, me);
    if (path === "/directory") {
      return json(route, demo
        ? { users: demo.users.map(({ id, email }) => ({ id, email })), groups: demo.groups.map(({ id, name }) => ({ id, name })) }
        : { users: [], groups: [] });
    }
    if (demo) {
      if (path === "/admin/users") return json(route, demo.users);
      if (path === "/admin/groups") return json(route, demo.groups);
      if (path === "/admin/audit") return json(route, demo.audit);
      if (path === "/admin/ingestion-report") return json(route, demo.ingestion);
      const accessMatch = /^\/documents\/([^/]+)\/access(?:\/([^/]+))?$/.exec(path);
      if (accessMatch) {
        const access = demo.access(accessMatch[1]!);
        if (method === "POST") {
          const body = JSON.parse(req.postData() ?? "{}") as { principal_type: "user" | "group"; principal_id: string; permission: "read" | "write" };
          const name = body.principal_type === "group"
            ? demo.groups.find((g) => g.id === body.principal_id)?.name ?? "group"
            : demo.users.find((u) => u.id === body.principal_id)?.email ?? "user";
          access.entries.push({ id: uid(), ...body, name });
        }
        if (method === "DELETE") access.entries = access.entries.filter((e) => e.id !== accessMatch[2]);
        return json(route, access);
      }
      const visMatch = /^\/documents\/([^/]+)$/.exec(path);
      if (visMatch && method === "PATCH") {
        const doc = docs.find((d) => d.id === visMatch[1]);
        const { visibility } = JSON.parse(req.postData() ?? "{}") as { visibility: "private" | "tenant" };
        if (doc) doc.visibility = visibility;
        demo.access(visMatch[1]!).visibility = visibility;
        return json(route, doc);
      }
    }
    if (path === "/admin/eval-runs") {
      return json(route, [
        { id: "r1", kind: "answers", dataset: "qa.jsonl", split: "test", git_sha: "abc1234", created_at: now(),
          config: { model: "claude-opus-5-5", effort: "medium" },
          metrics: { correctness_score: 0.82, groundedness: 0.95, citation_precision: 0.9, abstention_accuracy: 0.9,
                     leaks: 0, first_token_p50_ms: 1400, cost_mean_usd: 0.012 } },
        { id: "r2", kind: "retrieval", dataset: "qa.jsonl (dev)", split: "dev", git_sha: "abc1234", created_at: now(),
          config: {}, metrics: { hybrid: { "recall@5": 0.84, mrr: 0.71, "ndcg@10": 0.75, leaks: 0 },
                                  "hybrid+rerank": { "recall@5": 0.9, mrr: 0.8, "ndcg@10": 0.83, leaks: 0 } } },
      ]);
    }
    if (path === "/admin/usage") {
      const days = Array.from({ length: 7 }, (_, i) => {
        const d = new Date(Date.now() - (6 - i) * 86_400_000).toISOString().slice(0, 10);
        return { date: d, questions: i + 2, cost_usd: 0.01 * (i + 1), input_tokens: 4000, output_tokens: 600,
                 cache_read_tokens: 2000, not_found: i === 3 ? 1 : 0, errors: 0 };
      });
      return json(route, {
        days: 7, since: now(), questions: 35, cost_usd: 0.28, cost_per_question_usd: 0.008, p95_cost_per_question_usd: 0.02,
        cache_read_share: 0.33, today_cost_usd: 0.07, daily_budget_usd: 0.05, budget_action: "alert", budget_exceeded: true,
        daily: days,
        users: [{ user_id: "u1", email: "alice@example.com", questions: 35, cost_usd: 0.28, last_asked: now() }],
        models: [{ model: "claude-opus-5-5", questions: 35, cost_usd: 0.28, input_tokens: 28000, output_tokens: 4200 }],
        latency: [{ stage: "total", samples: 35, p50_ms: 4200, p95_ms: 9100 },
                  { stage: "first_token", samples: 35, p50_ms: 1300, p95_ms: 2600 }],
      });
    }
    if (path.startsWith("/admin/")) return json(route, []);

    // --- documents
    if (path === "/documents" && method === "GET") {
      // A new upload reports "parsing" on its first poll, then "ready".
      for (const d of docs) {
        const n = (polls.get(d.id) ?? 0) + 1;
        polls.set(d.id, n);
        if (n >= 2 && d.status === "parsing") Object.assign(d, { status: "ready", page_count: 2, title: demo ? "Remote Work Policy" : "Travel Policy" });
      }
      return json(route, { items: docs, total: docs.length, limit: 50, offset: 0 });
    }
    if (path === "/documents" && method === "POST") {
      const doc: DocumentOut = {
        id: uid(),
        owner_id: me.id,
        title: null,
        filename: demo ? "remote-work-policy.pdf" : "travel-policy.pdf",
        file_type: "pdf",
        mime_type: "application/pdf",
        size_bytes: PDF.length,
        sha256: "abc",
        status: "parsing",
        error: null,
        page_count: null,
        author: "Finance",
        created_at_src: null,
        language: "en",
        visibility: "private",
        version: 1,
        metadata: {},
        near_duplicate_of_id: null,
        created_at: now(),
        updated_at: now(),
      };
      docs.unshift(doc);
      return json(route, { document: doc, duplicate: false }, 202);
    }
    const docMatch = /^\/documents\/([^/]+)(\/file)?$/.exec(path);
    if (docMatch) {
      const doc = docs.find((d) => d.id === docMatch[1]);
      if (!doc) return json(route, { code: "not_found", message: "Document not found.", request_id: "r3" }, 404);
      if (docMatch[2]) return route.fulfill({ status: 200, contentType: "application/pdf", body: PDF });
      return json(route, doc);
    }

    // --- chat
    if (path === "/chat" && method === "GET") return json(route, [...chats.values()].map(({ messages: _m, ...c }) => c));
    if (path === "/chat" && method === "POST") {
      const c: ConversationDetail = { id: uid(), title: "", created_at: now(), updated_at: now(), messages: [] };
      chats.set(c.id, c);
      return json(route, c, 201);
    }
    const chatMatch = /^\/chat\/([^/]+)(\/messages)?$/.exec(path);
    if (chatMatch) {
      const c = chats.get(chatMatch[1]!);
      if (!c) return json(route, { code: "not_found", message: "Conversation not found.", request_id: "r4" }, 404);
      if (!chatMatch[2]) return json(route, c);
      const question = (JSON.parse(req.postData() ?? "{}") as { content: string }).content;
      state.asked++;
      c.title ||= question.slice(0, 80);
      c.messages.push(message("user", question, [], {}));
      const { events, stored } = answerFor(state.answer, demo ? demo.docs[0] : docs[0], !demo);
      c.messages.push(stored);
      const body = events.map(([event, data]) => `event: ${event}\r\ndata: ${JSON.stringify(data)}\r\n\r\n`).join(": ping\r\n\r\n");
      return route.fulfill({ status: 200, contentType: "text/event-stream", body });
    }

    return json(route, { code: "not_mocked", message: `${method} ${path} is not mocked`, request_id: "r5" }, 501);
  });

  return { me, docs, chats, state };
}

function message(role: "user" | "assistant", content: string, citations: MessageOut["citations"], metadata: MessageOut["metadata"]): MessageOut {
  return { id: uid(), role, content, citations, metadata, created_at: now() };
}

/** `degraded`: report that reranking was unavailable (the behavioural tests check that notice). */
function answerFor(mode: AnswerMode, doc: DocumentOut | undefined, degraded = true) {
  const notes = degraded ? ["rerank_unavailable"] : [];
  const source = {
    source: 1,
    title: "Travel Policy — p.2",
    document_id: doc?.id,
    document_title: "Travel Policy",
    filename: "travel-policy.pdf",
    page_start: 2,
    page_end: 2,
    heading_path: ["Hotels"],
    chunk_ids: ["c1"],
    score: 0.91,
  };
  const timings_ms = { retrieval: 120, first_token: 640, generation: 900, total: 1100 };
  const usage = { input_tokens: 1800, output_tokens: 60, cache_read_tokens: 640, cache_write_tokens: 0, cost_usd: 0.0085 };

  if (mode === "not_found") {
    const text = "I couldn't find this in your documents.";
    const meta = { sources: [], not_found: true, degraded: [], spans: [], timings_ms, request_id: "req-nf" };
    return {
      events: [
        ["sources", { sources: [], not_found: true, degraded: [], search_query: "q" }],
        ["delta", { text }],
        ["done", { text, citations: [], ...meta, message_id: "m" }],
      ] as [string, unknown][],
      stored: message("assistant", text, [], meta),
    };
  }

  if (mode === "error") {
    const partial = "Hotels in Paris";
    const meta = { sources: [source], not_found: false, degraded: [], error: "llm_unavailable", request_id: "req-err" };
    return {
      events: [
        ["sources", { sources: [source], not_found: false, degraded: [], search_query: "q" }],
        ["delta", { text: partial }],
        ["error", { code: "llm_unavailable", message: "The answer model is unavailable right now.", retryable: true, partial: true, request_id: "req-err" }],
      ] as [string, unknown][],
      stored: message("assistant", partial, [], meta),
    };
  }

  const citation = { ...source, title: undefined, score: undefined, cited_text: QUOTE };
  const text = `${QUOTE} Other cities use the standard rate.`;
  const spans = [{ start: 0, end: QUOTE.length, citations: [0] }];
  const meta = {
    spans,
    sources: [source],
    not_found: false,
    degraded: notes,
    model: "claude-opus-5-5",
    stop_reason: "end_turn",
    citation_coverage: 0.55,
    usage,
    helper_usage: { ...usage, cost_usd: 0 },
    search_query: "hotel limit Paris",
    timings_ms,
    request_id: "req-ok",
  };
  return {
    events: [
      ["sources", { sources: [source], not_found: false, degraded: notes, search_query: "hotel limit Paris" }],
      ["citation", { index: 0, span_start: 0, ...citation }],
      ["delta", { text: QUOTE.slice(0, 20) }],
      ["delta", { text: QUOTE.slice(20) }],
      ["delta", { text: " Other cities use the standard rate." }],
      ["done", { text, citations: [citation], ...meta, message_id: "m" }],
    ] as [string, unknown][],
    stored: message("assistant", text, [citation], meta),
  };
}

/** The demo organisation behind the screenshots (MockOptions.demo). */
function seedDemo(me: Me) {
  const ago = (days: number) => new Date(Date.now() - days * 86_400_000).toISOString();
  const doc = (over: Partial<DocumentOut>): DocumentOut => ({
    id: uid(),
    owner_id: me.id,
    title: null,
    filename: "document.pdf",
    file_type: "pdf",
    mime_type: "application/pdf",
    size_bytes: 180_000,
    sha256: "abc",
    status: "ready",
    error: null,
    page_count: 2,
    author: null,
    created_at_src: null,
    language: "en",
    visibility: "tenant",
    version: 1,
    metadata: {},
    near_duplicate_of_id: null,
    created_at: ago(3),
    updated_at: ago(3),
    ...over,
  });
  const travel = doc({ title: "Travel Policy", filename: "travel-policy.pdf", author: "Finance", page_count: 2, created_at: ago(9) });
  const docs: DocumentOut[] = [
    travel,
    doc({ title: "Security Standard", filename: "security-standard.md", file_type: "md", mime_type: "text/markdown", size_bytes: 14_200, page_count: 1, created_at: ago(8) }),
    doc({ title: "Leave Policy", filename: "leave-policy.docx", file_type: "docx", size_bytes: 41_000, page_count: 3, created_at: ago(7),
          mime_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document" }),
    doc({ title: "Expense receipts 2025", filename: "expense-receipts-scan.pdf", page_count: 12, size_bytes: 2_400_000, visibility: "private",
          metadata: { needs_ocr: true, low_text_pages: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }, created_at: ago(5) }),
    doc({ title: "Travel Policy", filename: "travel-policy-2026.pdf", visibility: "private", near_duplicate_of_id: travel.id, created_at: ago(1) }),
    doc({ title: null, filename: "supplier-contract.pdf", status: "failed", page_count: null, visibility: "private",
          error: "The PDF is password-protected.", created_at: ago(0.2) }),
  ];

  const users: UserOut[] = [
    { id: me.id, email: me.email, role: me.role, is_active: true, created_at: ago(30), groups: [] },
    { id: uid(), email: "bob@acme.test", role: "editor", is_active: true, created_at: ago(28), groups: [] },
    { id: uid(), email: "carol@acme.test", role: "viewer", is_active: true, created_at: ago(20), groups: [] },
    { id: uid(), email: "dave@acme.test", role: "viewer", is_active: false, created_at: ago(15), groups: [] },
  ];
  const groups: GroupOut[] = [
    { id: uid(), name: "Finance", member_ids: [users[1]!.id] },
    { id: uid(), name: "Engineering", member_ids: [users[2]!.id, users[3]!.id] },
  ];
  users[1]!.groups = [groups[0]!.id];
  users[2]!.groups = [groups[1]!.id];
  users[3]!.groups = [groups[1]!.id];

  const accessByDoc = new Map<string, AccessOut>();
  const access = (id: string): AccessOut => {
    let entry = accessByDoc.get(id);
    if (!entry) {
      const d = docs.find((x) => x.id === id);
      entry = {
        document_id: id,
        owner_id: me.id,
        visibility: d?.visibility === "tenant" ? "tenant" : "private",
        entries: id === docs[3]!.id ? [{ id: uid(), principal_type: "group", principal_id: groups[0]!.id, name: "Finance", permission: "read" }] : [],
      };
      accessByDoc.set(id, entry);
    }
    return entry;
  };

  const audit: AuditOut[] = [
    ["chat.query", "conversation", 0.01], ["document.share", "document", 0.3], ["document.upload", "document", 0.4],
    ["auth.login_failed", null, 0.5], ["auth.login", null, 0.6], ["user.update", "user", 2], ["group.member_add", "group", 3],
    ["user.create", "user", 4], ["document.download", "document", 5],
  ].map(([action, target, days]) => ({
    id: uid(),
    user_id: action === "auth.login_failed" ? null : me.id,
    action: action as string,
    target_type: target as string | null,
    target_id: target ? uid() : null,
    ip: "172.18.0.7",
    details: action === "auth.login_failed" ? { email: "dave@acme.test" } : {},
    created_at: ago(days as number),
  }));

  const ingestion = {
    documents_total: docs.length,
    documents_by_status: { ready: 5, failed: 1 },
    pages_total: 21,
    chunks_total: 64,
    avg_chunk_tokens: 412.6,
    duplicate_chunks: 7,
    chunks_by_embedding_model: { "BAAI/bge-m3": 64 },
    exact_duplicate_uploads: 2,
    near_duplicates_pending: 1,
    embedding_tokens: 31_840,
    embedding_cost_usd: 0,
    embedding_cache_hits: 12,
  };
  return { docs, users, groups, access, audit, ingestion };
}
