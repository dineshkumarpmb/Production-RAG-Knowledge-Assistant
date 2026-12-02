import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState, type DragEvent } from "react";
import { api } from "../lib/api";
import type { UploadResponse } from "../lib/types";
import { Badge, Button, Spinner } from "./ui";

const ACCEPT = ".pdf,.docx,.txt,.md";
const ALLOWED = /\.(pdf|docx|txt|md)$/i;

interface Item {
  key: string;
  name: string;
  state: "uploading" | "queued" | "duplicate" | "error";
  message?: string;
}

export function UploadZone() {
  const queryClient = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [items, setItems] = useState<Item[]>([]);

  const update = (key: string, patch: Partial<Item>) =>
    setItems((list) => list.map((i) => (i.key === key ? { ...i, ...patch } : i)));

  async function uploadAll(files: File[]) {
    const batch = files.map((f, n) => ({ file: f, key: `${Date.now()}-${n}-${f.name}` }));
    setItems((list) => [
      ...batch.map(({ file, key }): Item =>
        ALLOWED.test(file.name)
          ? { key, name: file.name, state: "uploading" }
          : { key, name: file.name, state: "error", message: "Only PDF, DOCX, TXT and Markdown files." },
      ),
      ...list,
    ]);
    // One at a time: the server rate-limits uploads and parses them one by one anyway.
    for (const { file, key } of batch) {
      if (!ALLOWED.test(file.name)) continue;
      const form = new FormData();
      form.append("file", file);
      try {
        const result = await api.upload<UploadResponse>("/documents", form);
        update(key, result.duplicate ? { state: "duplicate", message: "Already in the library." } : { state: "queued" });
      } catch (err) {
        update(key, { state: "error", message: err instanceof Error ? err.message : "Upload failed." });
      }
      void queryClient.invalidateQueries({ queryKey: ["documents"] });
    }
  }

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    void uploadAll([...e.dataTransfer.files]);
  };

  return (
    <div>
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        className={`flex flex-col items-center gap-2 rounded-lg border-2 border-dashed px-4 py-6 text-center text-sm transition ${
          over ? "border-accent bg-accent-soft" : "border-line bg-surface"
        }`}
      >
        <p>
          <span className="font-medium">Drop files here</span> <span className="text-muted">or</span>{" "}
          <Button variant="secondary" onClick={() => input.current?.click()}>
            Choose files
          </Button>
        </p>
        <p className="text-xs text-muted">PDF, DOCX, TXT or Markdown, up to 50 MB each. New documents are private to you until you share them.</p>
        <input
          ref={input}
          type="file"
          multiple
          accept={ACCEPT}
          className="hidden"
          data-testid="file-input"
          onChange={(e) => {
            void uploadAll([...(e.target.files ?? [])]);
            e.target.value = "";
          }}
        />
      </div>
      {items.length > 0 && (
        <ul className="mt-2 space-y-1 text-sm" aria-label="Uploads">
          {items.slice(0, 6).map((i) => (
            <li key={i.key} className="flex items-center gap-2">
              {i.state === "uploading" && <Spinner label="Uploading" />}
              {i.state === "queued" && <Badge tone="ok">uploaded</Badge>}
              {i.state === "duplicate" && <Badge>duplicate</Badge>}
              {i.state === "error" && <Badge tone="bad">failed</Badge>}
              <span className="truncate">{i.name}</span>
              {i.message && <span className="truncate text-muted">{i.message}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
