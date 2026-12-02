import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../lib/api";
import { useAuth } from "../lib/auth";
import type { AccessOut, Directory, DocumentOut } from "../lib/types";
import { Button, ErrorNote, inputClass, Modal, Spinner } from "./ui";

export function ShareDialog({ doc, onClose }: { doc: DocumentOut | null; onClose: () => void }) {
  return (
    <Modal open={doc !== null} onClose={onClose} title={`Share “${doc?.title || doc?.filename || ""}”`}>
      {doc && <ShareForm doc={doc} />}
    </Modal>
  );
}

function ShareForm({ doc }: { doc: DocumentOut }) {
  const { me } = useAuth();
  const queryClient = useQueryClient();
  const key = ["access", doc.id];
  const access = useQuery({ queryKey: key, queryFn: () => api.get<AccessOut>(`/documents/${doc.id}/access`) });
  const directory = useQuery({ queryKey: ["directory"], queryFn: () => api.get<Directory>("/directory") });
  const [target, setTarget] = useState("");
  const [permission, setPermission] = useState<"read" | "write">("read");

  const done = (data: AccessOut) => {
    queryClient.setQueryData(key, data);
    void queryClient.invalidateQueries({ queryKey: ["documents"] });
  };
  const share = useMutation({
    mutationFn: (v: { type: string; id: string; permission: string }) =>
      api.post<AccessOut>(`/documents/${doc.id}/access`, {
        principal_type: v.type,
        principal_id: v.id,
        permission: v.permission,
      }),
    onSuccess: (data) => {
      done(data);
      setTarget("");
    },
  });
  const unshare = useMutation({
    mutationFn: (entryId: string) => api.delete<AccessOut>(`/documents/${doc.id}/access/${entryId}`),
    onSuccess: done,
  });
  const visibility = useMutation({
    mutationFn: (v: "private" | "tenant") => api.patch<DocumentOut>(`/documents/${doc.id}`, { visibility: v }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: key });
      void queryClient.invalidateQueries({ queryKey: ["documents"] });
    },
  });

  if (access.isPending || directory.isPending) return <Spinner />;
  if (access.error || directory.error) return <ErrorNote error={access.error ?? directory.error} />;

  const granted = new Set(access.data.entries.map((e) => `${e.principal_type}:${e.principal_id}`));
  const users = directory.data.users.filter((u) => u.id !== doc.owner_id && !granted.has(`user:${u.id}`));
  const groups = directory.data.groups.filter((g) => !granted.has(`group:${g.id}`));
  const orgWide = access.data.visibility === "tenant";

  return (
    <div className="space-y-5 text-sm">
      <fieldset>
        <legend className="mb-2 font-medium">Who can find it</legend>
        <label className="flex items-center gap-2">
          <input type="radio" name="vis" checked={!orgWide} disabled={visibility.isPending} onChange={() => visibility.mutate("private")} />
          Only the owner and the people and groups below
        </label>
        <label className="mt-1 flex items-center gap-2">
          <input type="radio" name="vis" checked={orgWide} disabled={visibility.isPending} onChange={() => visibility.mutate("tenant")} />
          Everyone in {me?.organisation || "the organisation"} (read only)
        </label>
      </fieldset>

      <div>
        <p className="mb-2 font-medium">People and groups</p>
        {access.data.entries.length === 0 ? (
          <p className="text-muted">Not shared with anyone yet.</p>
        ) : (
          <ul className="divide-y divide-line rounded-md border border-line">
            {access.data.entries.map((e) => (
              <li key={e.id} className="flex items-center gap-2 px-3 py-2">
                <span className="flex-1 truncate">
                  {e.name}
                  {e.principal_type === "group" && <span className="ml-1 text-muted">(group)</span>}
                </span>
                <select
                  aria-label={`Permission for ${e.name}`}
                  className="rounded border border-line bg-surface px-1 py-0.5"
                  value={e.permission}
                  onChange={(ev) => share.mutate({ type: e.principal_type, id: e.principal_id, permission: ev.target.value })}
                >
                  <option value="read">can read</option>
                  <option value="write">can reprocess</option>
                </select>
                <Button variant="ghost" aria-label={`Remove ${e.name}`} onClick={() => unshare.mutate(e.id)}>
                  Remove
                </Button>
              </li>
            ))}
          </ul>
        )}
      </div>

      <form
        className="flex flex-wrap gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          const [type, id] = target.split(":");
          if (type && id) share.mutate({ type, id, permission });
        }}
      >
        <select aria-label="Share with" className={`${inputClass} min-w-0 flex-1`} value={target} onChange={(e) => setTarget(e.target.value)}>
          <option value="">Add a person or group…</option>
          {groups.length > 0 && (
            <optgroup label="Groups">
              {groups.map((g) => (
                <option key={g.id} value={`group:${g.id}`}>
                  {g.name}
                </option>
              ))}
            </optgroup>
          )}
          {users.length > 0 && (
            <optgroup label="People">
              {users.map((u) => (
                <option key={u.id} value={`user:${u.id}`}>
                  {u.email}
                </option>
              ))}
            </optgroup>
          )}
        </select>
        <select aria-label="Permission" className="rounded-md border border-line bg-surface px-2" value={permission} onChange={(e) => setPermission(e.target.value as "read" | "write")}>
          <option value="read">can read</option>
          <option value="write">can reprocess</option>
        </select>
        <Button type="submit" variant="primary" disabled={!target || share.isPending}>
          Share
        </Button>
      </form>
      <ErrorNote error={share.error ?? unshare.error ?? visibility.error} />
      <p className="text-xs text-muted">Only the owner can delete the document or change who can see it.</p>
    </div>
  );
}
