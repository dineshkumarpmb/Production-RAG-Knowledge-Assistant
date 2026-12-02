// Shapes returned by the FastAPI backend (see backend/app/api). Kept by hand: the SSE events
// are not in the OpenAPI schema, and these are the only fields the UI reads.

export type Role = "admin" | "editor" | "viewer";
export type DocumentStatus = "queued" | "parsing" | "embedding" | "ready" | "failed" | "duplicate";
export type FileType = "pdf" | "docx" | "txt" | "md";
export type Visibility = "private" | "group" | "tenant";

export interface TokenPair {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number; // seconds
}

export interface Me {
  id: string;
  email: string;
  role: Role;
  tenant_id: string;
  organisation: string;
  groups: string[];
}

export interface DocumentOut {
  id: string;
  owner_id: string;
  title: string | null;
  filename: string;
  file_type: FileType;
  mime_type: string;
  size_bytes: number;
  sha256: string;
  status: DocumentStatus;
  error: string | null;
  page_count: number | null;
  author: string | null;
  created_at_src: string | null;
  language: string | null;
  visibility: Visibility;
  version: number;
  metadata: Record<string, unknown>;
  near_duplicate_of_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentList {
  items: DocumentOut[];
  total: number;
  limit: number;
  offset: number;
}

export interface UploadResponse {
  document: DocumentOut;
  duplicate: boolean;
}

export interface PageOut {
  page_number: number;
  text: string;
  char_count: number;
  is_low_text: boolean;
  headings: { text: string; level: number; char_offset: number }[];
}

export interface PageList {
  document_id: string;
  page_mode: string | null;
  items: PageOut[];
  total: number;
}

export interface AccessEntry {
  id: string;
  principal_type: "user" | "group";
  principal_id: string;
  name: string;
  permission: "read" | "write";
}

export interface AccessOut {
  document_id: string;
  owner_id: string;
  visibility: Visibility;
  entries: AccessEntry[];
}

export interface Directory {
  users: { id: string; email: string }[];
  groups: { id: string; name: string }[];
}

// --- chat ----------------------------------------------------------------------------------

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

/** A cited passage. Citations to documents the user can no longer read come back redacted. */
export interface Citation {
  source: number; // 1-based passage number, matches Source.source
  document_id?: string;
  document_title?: string | null;
  filename?: string;
  page_start?: number;
  page_end?: number;
  heading_path?: string[];
  chunk_ids?: string[];
  cited_text?: string;
  redacted?: boolean;
  reason?: string;
}

/** A context passage sent to the model (the `sources` event). */
export interface Source {
  source: number;
  title?: string;
  document_id?: string;
  document_title?: string | null;
  filename?: string;
  page_start?: number;
  page_end?: number;
  heading_path?: string[];
  chunk_ids?: string[];
  score?: number;
  redacted?: boolean;
  reason?: string;
}

export interface Span {
  start: number;
  end: number;
  citations: number[]; // indices into the answer's citation list
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  cost_usd: number;
}

/** Stored with each assistant message, and sent in the `done` event. */
export interface AnswerMetadata {
  spans?: Span[];
  sources?: Source[];
  not_found?: boolean;
  degraded?: string[];
  model?: string | null;
  stop_reason?: string | null;
  fallback_used?: boolean;
  truncated?: boolean;
  refusal_category?: string | null;
  citation_coverage?: number;
  usage?: Usage;
  helper_usage?: Usage;
  search_query?: string;
  history_messages?: number;
  summary_used?: boolean;
  cancelled?: boolean;
  request_id?: string | null;
  timings_ms?: Record<string, number>;
  error?: string | null;
}

export interface MessageOut {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  metadata: AnswerMetadata;
  created_at: string;
}

export interface ConversationDetail extends Conversation {
  messages: MessageOut[];
}

// --- SSE events of POST /chat/{id}/messages --------------------------------------------------

export interface SourcesEvent {
  sources: Source[];
  not_found: boolean;
  degraded: string[];
  search_query: string;
}
export interface CitationEvent extends Citation {
  index: number;
  span_start: number;
}
export interface DoneEvent extends AnswerMetadata {
  text: string;
  citations: Citation[];
  message_id: string;
}
export interface ErrorEvent {
  code: string;
  message: string;
  retryable: boolean;
  partial: boolean;
  request_id: string | null;
}

export type AnswerEvent =
  | { event: "sources"; data: SourcesEvent }
  | { event: "delta"; data: { text: string } }
  | { event: "citation"; data: CitationEvent }
  | { event: "reset"; data: { reason: string; model: string | null } }
  | { event: "done"; data: DoneEvent }
  | { event: "error"; data: ErrorEvent };

// --- admin ---------------------------------------------------------------------------------

export interface UserOut {
  id: string;
  email: string;
  role: Role;
  is_active: boolean;
  created_at: string;
  groups: string[];
}

export interface GroupOut {
  id: string;
  name: string;
  member_ids: string[];
}

export interface AuditOut {
  id: string;
  user_id: string | null;
  action: string;
  target_type: string | null;
  target_id: string | null;
  ip: string | null;
  details: Record<string, unknown>;
  created_at: string;
}

export interface IngestionReport {
  documents_total: number;
  documents_by_status: Record<string, number>;
  pages_total: number;
  chunks_total: number;
  avg_chunk_tokens: number | null;
  duplicate_chunks: number;
  chunks_by_embedding_model: Record<string, number>;
  exact_duplicate_uploads: number;
  near_duplicates_pending: number;
  embedding_tokens: number;
  embedding_cost_usd: number;
  embedding_cache_hits: number;
}

export interface EvalRun {
  id: string;
  kind: "retrieval" | "answers";
  dataset: string;
  split: string;
  config: Record<string, unknown>;
  // answers: flat metrics; retrieval: metrics per search configuration
  metrics: Record<string, unknown>;
  git_sha: string | null;
  created_at: string;
}

// GET /admin/usage
export interface UsageDay {
  date: string; // YYYY-MM-DD (UTC)
  questions: number;
  cost_usd: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  not_found: number;
  errors: number;
}

export interface UsageReport {
  days: number;
  since: string;
  questions: number;
  cost_usd: number;
  cost_per_question_usd: number | null;
  p95_cost_per_question_usd: number | null;
  cache_read_share: number | null;
  today_cost_usd: number;
  daily_budget_usd: number | null;
  budget_action: "alert" | "block";
  budget_exceeded: boolean;
  daily: UsageDay[];
  users: { user_id: string; email: string | null; questions: number; cost_usd: number; last_asked: string }[];
  models: { model: string; questions: number; cost_usd: number; input_tokens: number; output_tokens: number }[];
  latency: { stage: string; samples: number; p50_ms: number | null; p95_ms: number | null }[];
}
