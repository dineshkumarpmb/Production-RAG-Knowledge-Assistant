import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ShareDialog } from "../components/ShareDialog";
import { UploadZone } from "../components/UploadZone";
import { Badge, Button, Empty, ErrorNote, formatBytes, formatDate, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { canManage, useAuth } from "../lib/auth";
import type { DocumentList, DocumentOut, DocumentStatus } from "../lib/types";

const PAGE = 50;
const IN_PROGRESS: DocumentStatus[] = ["queued", "parsing", "embedding"];

export function StatusBadge({ doc }: { doc: DocumentOut }) {
  if (IN_PROGRESS.includes(doc.status))
    return (
      <Badge tone="accent">
        <span className="size-1.5 animate-pulse rounded-full bg-accent" />
        {doc.status}
      </Badge>
    );
  if (doc.status === "ready") return <Badge tone="ok">ready</Badge>;
  if (doc.status === "failed")
    return (
      <span title={doc.error ?? undefined}>
        <Badge tone="bad">failed</Badge>
      </span>
    );
  return <Badge>{doc.status}</Badge>;
}

export function LibraryPage() {
  const { me } = useAuth();
  const queryClient = useQueryClient();
  const [offset, setOffset] = useState(0);
  const [sharing, setSharing] = useState<DocumentOut | null>(null);

  const docs = useQuery({
    queryKey: ["documents", offset],
    queryFn: () => api.get<DocumentList>(`/documents?limit=${PAGE}&offset=${offset}`),
    placeholderData: keepPreviousData,
    // Poll while anything is still being processed, so badges move to "ready" by themselves.
    refetchInterval: (q) => (q.state.data?.items.some((d) => IN_PROGRESS.includes(d.status)) ? 2000 : false),
  });

  const refresh = () => queryClient.invalidateQueries({ queryKey: ["documents"] });
  const remove = useMutation({ mutationFn: (id: string) => api.delete(`/documents/${id}`), onSuccess: refresh });
  const reprocess = useMutation({ mutationFn: (id: string) => api.post(`/documents/${id}/reprocess`), onSuccess: refresh });
  const resolve = useMutation({
    mutationFn: (v: { id: string; action: "keep_both" | "replace" }) =>
      api.post(`/documents/${v.id}/near-duplicate`, { action: v.action }),
    onSuccess: refresh,
  });

  const canUpload = me?.role === "admin" || me?.role === "editor";
  const items = docs.data?.items ?? [];
  const titles = new Map(items.map((d) => [d.id, d.title || d.filename]));

  return (
    <div className="mx-auto h-full max-w-6xl overflow-y-auto px-4 py-6">
      <div className="mb-4 flex items-baseline justify-between gap-4">
        <h1 className="text-xl font-semibold">Library</h1>
        {docs.data && <span className="text-sm text-muted">{docs.data.total} document{docs.data.total === 1 ? "" : "s"} you can read</span>}
      </div>

      {canUpload ? (
        <UploadZone />
      ) : (
        <p className="rounded-md bg-raised px-3 py-2 text-sm text-muted">Viewers can read and ask questions. Ask an editor or admin to upload documents.</p>
      )}

      <ErrorNote error={docs.error ?? remove.error ?? reprocess.error ?? resolve.error} className="mt-4" />

      <div className="mt-6 overflow-x-auto rounded-lg border border-line bg-surface">
        {docs.isPending ? (
          <div className="p-8 text-center">
            <Spinner />
          </div>
        ) : items.length === 0 ? (
          <Empty title="No documents yet">
            {canUpload ? "Upload a PDF, Word file or text file to start asking questions about it." : "Nothing has been shared with you yet."}
          </Empty>
        ) : (
          <table className="w-full text-sm">
            <thead className="border-b border-line text-left text-xs text-muted">
              <tr>
                <th className="px-3 py-2 font-medium">Document</th>
                <th className="px-3 py-2 font-medium">Status</th>
                <th className="hidden px-3 py-2 font-medium md:table-cell">Pages</th>
                <th className="hidden px-3 py-2 font-medium md:table-cell">Size</th>
                <th className="hidden px-3 py-2 font-medium lg:table-cell">Access</th>
                <th className="hidden px-3 py-2 font-medium lg:table-cell">Added</th>
                <th className="px-3 py-2" />
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {items.map((doc) => {
                const manage = canManage(me, doc.owner_id);
                const nearDup = doc.near_duplicate_of_id;
                return (
                  <tr key={doc.id} className="align-top">
                    <td className="max-w-xs px-3 py-2">
                      {doc.status === "ready" ? (
                        <Link to={`/documents/${doc.id}`} className="font-medium hover:underline">
                          {doc.title || doc.filename}
                        </Link>
                      ) : (
                        <span className="font-medium">{doc.title || doc.filename}</span>
                      )}
                      <div className="truncate text-xs text-muted">
                        {doc.file_type.toUpperCase()}
                        {doc.title && ` · ${doc.filename}`}
                        {doc.version > 1 && ` · v${doc.version}`}
                      </div>
                      {doc.status === "failed" && doc.error && <div className="mt-1 text-xs text-bad">{doc.error}</div>}
                      {doc.metadata["needs_ocr"] === true && (
                        <div className="mt-1">
                          <Badge tone="warn">mostly scanned: text may be missing</Badge>
                        </div>
                      )}
                      {nearDup && manage && (
                        <div className="mt-2 rounded-md bg-warn-soft p-2 text-xs text-warn">
                          Looks like a new version of “{titles.get(nearDup) ?? "an existing document"}”.
                          <div className="mt-1 flex gap-2">
                            <Button variant="secondary" disabled={resolve.isPending} onClick={() => resolve.mutate({ id: doc.id, action: "replace" })}>
                              Replace old
                            </Button>
                            <Button variant="ghost" disabled={resolve.isPending} onClick={() => resolve.mutate({ id: doc.id, action: "keep_both" })}>
                              Keep both
                            </Button>
                          </div>
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2">
                      <StatusBadge doc={doc} />
                    </td>
                    <td className="hidden px-3 py-2 text-muted md:table-cell">{doc.page_count ?? "–"}</td>
                    <td className="hidden px-3 py-2 text-muted md:table-cell">{formatBytes(doc.size_bytes)}</td>
                    <td className="hidden px-3 py-2 lg:table-cell">
                      {doc.owner_id === me?.id ? (
                        <Badge tone={doc.visibility === "tenant" ? "accent" : "neutral"}>{doc.visibility === "tenant" ? "organisation" : "yours"}</Badge>
                      ) : (
                        <Badge>shared with you</Badge>
                      )}
                    </td>
                    <td className="hidden px-3 py-2 whitespace-nowrap text-muted lg:table-cell">{formatDate(doc.created_at)}</td>
                    <td className="px-3 py-2">
                      <div className="flex justify-end gap-1">
                        {doc.status === "failed" && manage && (
                          <Button variant="ghost" disabled={reprocess.isPending} onClick={() => reprocess.mutate(doc.id)}>
                            Retry
                          </Button>
                        )}
                        {manage && (
                          <Button variant="ghost" onClick={() => setSharing(doc)}>
                            Share
                          </Button>
                        )}
                        {manage && (
                          <Button
                            variant="ghost"
                            className="text-bad"
                            disabled={remove.isPending}
                            onClick={() => {
                              if (confirm(`Delete “${doc.title || doc.filename}”? Its answers in chats will show as removed.`)) remove.mutate(doc.id);
                            }}
                          >
                            Delete
                          </Button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>

      {docs.data && docs.data.total > PAGE && (
        <div className="mt-3 flex items-center justify-end gap-2 text-sm">
          <Button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
            Previous
          </Button>
          <span className="text-muted">
            {offset + 1}–{Math.min(offset + PAGE, docs.data.total)} of {docs.data.total}
          </span>
          <Button disabled={offset + PAGE >= docs.data.total} onClick={() => setOffset(offset + PAGE)}>
            Next
          </Button>
        </div>
      )}

      <ShareDialog doc={sharing} onClose={() => setSharing(null)} />
    </div>
  );
}
