import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { Badge, Button, ErrorNote, formatDate, formatUsd, inputClass, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { useAuth } from "../lib/auth";
import type { AuditOut, EvalRun, GroupOut, IngestionReport, Role, UserOut } from "../lib/types";

const TABS = ["Users", "Groups", "Ingestion", "Evaluation", "Audit log"] as const;
type Tab = (typeof TABS)[number];

export default function AdminPage() {
  const [tab, setTab] = useState<Tab>("Users");
  return (
    <div className="mx-auto h-full max-w-5xl overflow-y-auto px-4 py-6">
      <h1 className="mb-4 text-xl font-semibold">Admin</h1>
      <div role="tablist" className="mb-6 flex gap-1 border-b border-line">
        {TABS.map((t) => (
          <button
            key={t}
            role="tab"
            type="button"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm font-medium ${tab === t ? "border-accent text-fg" : "border-transparent text-muted hover:text-fg"}`}
          >
            {t}
          </button>
        ))}
      </div>
      <div role="tabpanel">
        {tab === "Users" && <Users />}
        {tab === "Groups" && <Groups />}
        {tab === "Ingestion" && <Ingestion />}
        {tab === "Evaluation" && <Evaluation />}
        {tab === "Audit log" && <Audit />}
      </div>
    </div>
  );
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mb-6 rounded-lg border border-line bg-surface">
      <h2 className="border-b border-line px-4 py-2 text-sm font-semibold">{title}</h2>
      <div className="p-4">{children}</div>
    </section>
  );
}

function Users() {
  const { me } = useAuth();
  const queryClient = useQueryClient();
  const users = useQuery({ queryKey: ["admin-users"], queryFn: () => api.get<UserOut[]>("/admin/users") });
  const refresh = () => {
    void queryClient.invalidateQueries({ queryKey: ["admin-users"] });
    void queryClient.invalidateQueries({ queryKey: ["directory"] });
  };
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<Role>("viewer");
  const create = useMutation({
    mutationFn: () => api.post<UserOut>("/admin/users", { email, password, role }),
    onSuccess: () => {
      setEmail("");
      setPassword("");
      refresh();
    },
  });
  const update = useMutation({
    mutationFn: (v: { id: string; role?: Role; is_active?: boolean }) =>
      api.patch<UserOut>(`/admin/users/${v.id}`, { role: v.role, is_active: v.is_active }),
    onSuccess: refresh,
  });

  return (
    <>
      <Panel title="Add a user">
        <form
          className="flex flex-wrap gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            create.mutate();
          }}
        >
          <input className={`${inputClass} min-w-48 flex-1`} type="email" placeholder="Email" required value={email} onChange={(e) => setEmail(e.target.value)} aria-label="Email" />
          <input
            className={`${inputClass} min-w-48 flex-1`}
            type="password"
            placeholder="Initial password (12+ characters)"
            required
            minLength={12}
            autoComplete="new-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            aria-label="Initial password"
          />
          <select className="rounded-md border border-line bg-surface px-2 text-sm" value={role} onChange={(e) => setRole(e.target.value as Role)} aria-label="Role">
            <option value="viewer">viewer: reads and asks</option>
            <option value="editor">editor: also uploads</option>
            <option value="admin">admin: also manages users</option>
          </select>
          <Button type="submit" variant="primary" disabled={create.isPending}>
            Add user
          </Button>
        </form>
        <ErrorNote error={create.error} className="mt-2" />
      </Panel>

      <Panel title="Users">
        <ErrorNote error={users.error ?? update.error} />
        {users.isPending ? (
          <Spinner />
        ) : (
          <table className="w-full text-sm">
            <tbody className="divide-y divide-line">
              {users.data?.map((u) => (
                <tr key={u.id}>
                  <td className="py-2">
                    {u.email}
                    {u.id === me?.id && <span className="ml-1 text-muted">(you)</span>}
                  </td>
                  <td className="py-2">
                    <select
                      aria-label={`Role of ${u.email}`}
                      className="rounded border border-line bg-surface px-1 py-0.5"
                      value={u.role}
                      disabled={u.id === me?.id}
                      onChange={(e) => update.mutate({ id: u.id, role: e.target.value as Role })}
                    >
                      <option value="viewer">viewer</option>
                      <option value="editor">editor</option>
                      <option value="admin">admin</option>
                    </select>
                  </td>
                  <td className="py-2">{u.is_active ? <Badge tone="ok">active</Badge> : <Badge>deactivated</Badge>}</td>
                  <td className="py-2 text-right">
                    {u.id !== me?.id && (
                      <Button variant="ghost" onClick={() => update.mutate({ id: u.id, is_active: !u.is_active })}>
                        {u.is_active ? "Deactivate" : "Reactivate"}
                      </Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p className="mt-3 text-xs text-muted">Deactivating signs the user out everywhere. Admins have no extra access to documents.</p>
      </Panel>
    </>
  );
}

function Groups() {
  const queryClient = useQueryClient();
  const groups = useQuery({ queryKey: ["admin-groups"], queryFn: () => api.get<GroupOut[]>("/admin/groups") });
  const users = useQuery({ queryKey: ["admin-users"], queryFn: () => api.get<UserOut[]>("/admin/users") });
  const refresh = () => {
    void queryClient.invalidateQueries({ queryKey: ["admin-groups"] });
    void queryClient.invalidateQueries({ queryKey: ["admin-users"] });
    void queryClient.invalidateQueries({ queryKey: ["directory"] });
  };
  const [name, setName] = useState("");
  const create = useMutation({
    mutationFn: () => api.post<GroupOut>("/admin/groups", { name }),
    onSuccess: () => {
      setName("");
      refresh();
    },
  });
  const remove = useMutation({ mutationFn: (id: string) => api.delete(`/admin/groups/${id}`), onSuccess: refresh });
  const member = useMutation({
    mutationFn: (v: { group: string; user: string; add: boolean }) =>
      v.add ? api.put(`/admin/groups/${v.group}/members/${v.user}`) : api.delete(`/admin/groups/${v.group}/members/${v.user}`),
    onSuccess: refresh,
  });
  const email = new Map(users.data?.map((u) => [u.id, u.email]));

  return (
    <>
      <Panel title="New group">
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            create.mutate();
          }}
        >
          <input className={inputClass} placeholder="Group name, e.g. Finance" required value={name} onChange={(e) => setName(e.target.value)} aria-label="Group name" />
          <Button type="submit" variant="primary" disabled={create.isPending}>
            Create
          </Button>
        </form>
        <ErrorNote error={create.error} className="mt-2" />
      </Panel>
      <ErrorNote error={groups.error ?? remove.error ?? member.error} className="mb-4" />
      {groups.isPending && <Spinner />}
      {groups.data?.length === 0 && <p className="text-sm text-muted">No groups yet. Groups let owners share a document with a team in one step.</p>}
      {groups.data?.map((g) => {
        const outside = users.data?.filter((u) => !g.member_ids.includes(u.id)) ?? [];
        return (
          <Panel key={g.id} title={g.name}>
            <ul className="mb-3 flex flex-wrap gap-2">
              {g.member_ids.length === 0 && <li className="text-sm text-muted">No members.</li>}
              {g.member_ids.map((id) => (
                <li key={id} className="flex items-center gap-1 rounded-full bg-raised py-0.5 pr-1 pl-3 text-sm">
                  {email.get(id) ?? id}
                  <button
                    type="button"
                    className="rounded-full px-1.5 text-muted hover:bg-line"
                    aria-label={`Remove ${email.get(id)} from ${g.name}`}
                    onClick={() => member.mutate({ group: g.id, user: id, add: false })}
                  >
                    ✕
                  </button>
                </li>
              ))}
            </ul>
            <div className="flex flex-wrap gap-2">
              <select
                aria-label={`Add member to ${g.name}`}
                className="rounded-md border border-line bg-surface px-2 py-1 text-sm"
                value=""
                onChange={(e) => e.target.value && member.mutate({ group: g.id, user: e.target.value, add: true })}
              >
                <option value="">Add a member…</option>
                {outside.map((u) => (
                  <option key={u.id} value={u.id}>
                    {u.email}
                  </option>
                ))}
              </select>
              <Button variant="danger" className="ml-auto" onClick={() => confirm(`Delete group “${g.name}”? Documents shared with it are unshared.`) && remove.mutate(g.id)}>
                Delete group
              </Button>
            </div>
          </Panel>
        );
      })}
    </>
  );
}

function Stat({ label, value, note }: { label: string; value: ReactNode; note?: string }) {
  return (
    <div className="rounded-lg border border-line bg-surface p-4">
      <p className="text-xs text-muted">{label}</p>
      <p className="mt-1 text-2xl font-semibold tabular-nums">{value}</p>
      {note && <p className="mt-1 text-xs text-muted">{note}</p>}
    </div>
  );
}

function Ingestion() {
  const report = useQuery({
    queryKey: ["ingestion-report"],
    queryFn: () => api.get<IngestionReport>("/admin/ingestion-report"),
    refetchInterval: 10_000,
  });
  if (report.isPending) return <Spinner />;
  if (report.error) return <ErrorNote error={report.error} />;
  const r = report.data;
  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Documents" value={r.documents_total} />
        <Stat label="Pages" value={r.pages_total.toLocaleString()} />
        <Stat label="Chunks" value={r.chunks_total.toLocaleString()} note={r.avg_chunk_tokens ? `≈${Math.round(r.avg_chunk_tokens)} tokens each` : undefined} />
        <Stat label="Embedding cost" value={formatUsd(r.embedding_cost_usd)} note={`${r.embedding_tokens.toLocaleString()} tokens · ${r.embedding_cache_hits} cache hits`} />
        <Stat label="Duplicate uploads" value={r.exact_duplicate_uploads} note="exact same file" />
        <Stat label="Near-duplicates" value={r.near_duplicates_pending} note="waiting for the owner" />
        <Stat label="Repeated chunks" value={r.duplicate_chunks} note="boilerplate collapsed in search" />
      </div>
      <div className="mt-6 grid gap-6 md:grid-cols-2">
        <Panel title="Documents by status">
          <ul className="space-y-1 text-sm">
            {Object.entries(r.documents_by_status).map(([status, n]) => (
              <li key={status} className="flex justify-between">
                <span>{status}</span>
                <span className="tabular-nums">{n}</span>
              </li>
            ))}
          </ul>
        </Panel>
        <Panel title="Chunks by embedding model">
          <ul className="space-y-1 text-sm">
            {Object.entries(r.chunks_by_embedding_model).map(([model, n]) => (
              <li key={model} className="flex justify-between gap-4">
                <span className="truncate font-mono text-xs">{model}</span>
                <span className="tabular-nums">{n}</span>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </>
  );
}

function Audit() {
  const [action, setAction] = useState("");
  const log = useQuery({
    queryKey: ["audit", action],
    queryFn: () => api.get<AuditOut[]>(`/admin/audit?limit=200${action ? `&action=${encodeURIComponent(action)}` : ""}`),
  });
  const users = useQuery({ queryKey: ["admin-users"], queryFn: () => api.get<UserOut[]>("/admin/users") });
  const email = new Map(users.data?.map((u) => [u.id, u.email]));
  const actions = [
    "auth.register",
    "auth.login",
    "auth.login_failed",
    "auth.refresh_reuse",
    "document.upload",
    "document.download",
    "document.share",
    "document.unshare",
    "document.visibility",
    "document.replace",
    "document.delete",
    "chat.query",
    "user.create",
    "user.update",
    "group.create",
    "group.delete",
    "group.add_member",
    "group.remove_member",
  ];
  return (
    <>
      <select className="mb-4 rounded-md border border-line bg-surface px-2 py-1 text-sm" value={action} onChange={(e) => setAction(e.target.value)} aria-label="Filter by action">
        <option value="">All actions</option>
        {actions.map((a) => (
          <option key={a}>{a}</option>
        ))}
      </select>
      <ErrorNote error={log.error} />
      {log.isPending ? (
        <Spinner />
      ) : (
        <div className="overflow-x-auto rounded-lg border border-line bg-surface">
          <table className="w-full text-sm">
            <thead className="border-b border-line text-left text-xs text-muted">
              <tr>
                <th className="px-3 py-2 font-medium">When</th>
                <th className="px-3 py-2 font-medium">Action</th>
                <th className="px-3 py-2 font-medium">User</th>
                <th className="px-3 py-2 font-medium">Target</th>
                <th className="px-3 py-2 font-medium">IP</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {log.data?.map((e) => (
                <tr key={e.id}>
                  <td className="px-3 py-1.5 whitespace-nowrap text-muted">{formatDate(e.created_at)}</td>
                  <td className="px-3 py-1.5">
                    <Badge tone={e.action.includes("failed") || e.action.includes("reuse") ? "bad" : "neutral"}>{e.action}</Badge>
                  </td>
                  <td className="px-3 py-1.5">{e.user_id ? (email.get(e.user_id) ?? e.user_id.slice(0, 8)) : String(e.details["email"] ?? "–")}</td>
                  <td className="px-3 py-1.5 font-mono text-xs text-muted">{e.target_type ? `${e.target_type}:${e.target_id?.slice(0, 8)}` : "–"}</td>
                  <td className="px-3 py-1.5 font-mono text-xs text-muted">{e.ip ?? "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {log.data?.length === 0 && <p className="p-4 text-sm text-muted">No entries.</p>}
        </div>
      )}
    </>
  );
}

const pct = (v: unknown) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "–");
const num = (v: unknown, unit = "") => (typeof v === "number" ? `${v.toLocaleString()}${unit}` : "–");

function Evaluation() {
  const runs = useQuery({ queryKey: ["eval-runs"], queryFn: () => api.get<EvalRun[]>("/admin/eval-runs") });
  if (runs.isPending) return <Spinner />;
  if (runs.error) return <ErrorNote error={runs.error} />;
  const answers = runs.data.filter((r) => r.kind === "answers");
  const retrieval = runs.data.filter((r) => r.kind === "retrieval");
  if (runs.data.length === 0)
    return (
      <p className="text-sm text-muted">
        No evaluation runs yet. Runs of <code>python -m app.evaluation.retrieval</code> and <code>python -m app.evaluation.answers</code> by this
        organisation's evaluation accounts appear here; full per-question results are in <code>eval/reports/</code>.
      </p>
    );
  return (
    <>
      <Panel title="Answer quality">
        {answers.length === 0 ? (
          <p className="text-sm text-muted">No answer evaluations yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-muted">
                <tr>
                  {["When", "Split", "Model", "Correct", "Grounded", "Citation precision", "Abstention", "Leaks", "TTFT p50", "$ / question"].map((h) => (
                    <th key={h} className="px-2 py-1 font-medium whitespace-nowrap">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {answers.map((r) => {
                  const m = r.metrics;
                  return (
                    <tr key={r.id}>
                      <td className="px-2 py-1.5 whitespace-nowrap text-muted" title={r.git_sha ?? undefined}>
                        {formatDate(r.created_at)}
                      </td>
                      <td className="px-2 py-1.5">{r.split}</td>
                      <td className="px-2 py-1.5 whitespace-nowrap">
                        {String(r.config["model"] ?? "–")} <span className="text-muted">{String(r.config["effort"] ?? "")}</span>
                      </td>
                      <td className="px-2 py-1.5 tabular-nums">{pct(m["correctness_score"])}</td>
                      <td className="px-2 py-1.5 tabular-nums">{pct(m["groundedness"])}</td>
                      <td className="px-2 py-1.5 tabular-nums">{pct(m["citation_precision"])}</td>
                      <td className="px-2 py-1.5 tabular-nums">{pct(m["abstention_accuracy"])}</td>
                      <td className="px-2 py-1.5">
                        <Badge tone={m["leaks"] ? "bad" : "ok"}>{num(m["leaks"])}</Badge>
                      </td>
                      <td className="px-2 py-1.5 tabular-nums">{num(m["first_token_p50_ms"], " ms")}</td>
                      <td className="px-2 py-1.5 tabular-nums">{typeof m["cost_mean_usd"] === "number" ? formatUsd(m["cost_mean_usd"]) : "–"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
      <Panel title="Retrieval">
        {retrieval.length === 0 ? (
          <p className="text-sm text-muted">No retrieval evaluations yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-muted">
                <tr>
                  {["When", "Split", "Search", "Recall@5", "MRR", "nDCG@10", "Leaks"].map((h) => (
                    <th key={h} className="px-2 py-1 font-medium">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {retrieval.flatMap((r) =>
                  Object.entries(r.metrics as Record<string, Record<string, number>>).map(([setup, m], i) => (
                    <tr key={`${r.id}-${setup}`}>
                      <td className="px-2 py-1.5 whitespace-nowrap text-muted">{i === 0 ? formatDate(r.created_at) : ""}</td>
                      <td className="px-2 py-1.5">{i === 0 ? r.split : ""}</td>
                      <td className="px-2 py-1.5">{setup}</td>
                      <td className="px-2 py-1.5 tabular-nums">{pct(m["recall@5"])}</td>
                      <td className="px-2 py-1.5 tabular-nums">{num(m["mrr"])}</td>
                      <td className="px-2 py-1.5 tabular-nums">{num(m["ndcg@10"])}</td>
                      <td className="px-2 py-1.5">
                        <Badge tone={m["leaks"] ? "bad" : "ok"}>{num(m["leaks"] ?? 0)}</Badge>
                      </td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
      <p className="text-xs text-muted">Headline numbers only. Failure analysis and per-question results are in the report files under eval/reports/.</p>
    </>
  );
}
