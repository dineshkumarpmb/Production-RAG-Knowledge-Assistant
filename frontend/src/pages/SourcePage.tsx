import { useQuery } from "@tanstack/react-query";
import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { Badge, Button, ErrorNote, Spinner } from "../components/ui";
import { api, apiFetch } from "../lib/api";
import { findQuote } from "../lib/highlight";
import type { DocumentOut, PageList } from "../lib/types";
import { StatusBadge } from "./LibraryPage";

const PdfViewer = lazy(() => import("../components/PdfViewer").then((m) => ({ default: m.PdfViewer })));

interface ViewState {
  highlight?: string | null;
  pageStart?: number;
  pageEnd?: number;
}

function TextPage({ text, highlight }: { text: string; highlight: string | null }) {
  const markRef = useRef<HTMLElement>(null);
  const at = findQuote(text, highlight);
  useEffect(() => markRef.current?.scrollIntoView({ block: "center", behavior: "smooth" }), [text, highlight]);
  return (
    <div className="rounded-md border border-line bg-surface p-6 leading-relaxed whitespace-pre-wrap">
      {at ? (
        <>
          {text.slice(0, at[0])}
          <mark ref={markRef} className="rounded bg-cite px-0.5 text-fg">
            {text.slice(at[0], at[1])}
          </mark>
          {text.slice(at[1])}
        </>
      ) : (
        text || <span className="text-muted">This page has no text.</span>
      )}
    </div>
  );
}

export default function SourcePage() {
  const { documentId } = useParams();
  const [params, setParams] = useSearchParams();
  const location = useLocation();
  const navigate = useNavigate();
  const view = (location.state as ViewState | null) ?? {};
  const page = Math.max(1, Number(params.get("page")) || 1);
  const [pdfPages, setPdfPages] = useState<number | null>(null);
  const highlight = view.highlight ?? null;

  const doc = useQuery({ queryKey: ["document", documentId], queryFn: () => api.get<DocumentOut>(`/documents/${documentId}`) });
  const isPdf = doc.data?.file_type === "pdf";
  const file = useQuery({
    queryKey: ["document-file", documentId],
    // One Uint8Array per document, kept by the query cache: the viewer relies on its identity.
    queryFn: async () => new Uint8Array(await (await apiFetch(`/documents/${documentId}/file`)).arrayBuffer()),
    enabled: isPdf,
    staleTime: Infinity,
    structuralSharing: false,
  });
  const pages = useQuery({
    queryKey: ["document-pages", documentId],
    queryFn: () => api.get<PageList>(`/documents/${documentId}/pages?limit=500`),
    enabled: !!doc.data && !isPdf,
  });

  const total = isPdf ? (pdfPages ?? doc.data?.page_count ?? null) : (pages.data?.total ?? doc.data?.page_count ?? null);
  // Turning the page keeps the highlight only on the cited pages.
  const goTo = (n: number) =>
    setParams({ page: String(n) }, { replace: true, state: n >= (view.pageStart ?? 0) && n <= (view.pageEnd ?? 0) ? view : {} });

  async function download() {
    const blob = await (await apiFetch(`/documents/${documentId}/file`)).blob();
    const url = URL.createObjectURL(blob);
    const a = Object.assign(document.createElement("a"), { href: url, download: doc.data?.filename ?? "document" });
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const pageText = pages.data?.items.find((p) => p.page_number === page);

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center gap-3 border-b border-line bg-surface px-4 py-2">
        <Button variant="ghost" onClick={() => (location.key !== "default" ? navigate(-1) : navigate("/library"))}>
          ← Back
        </Button>
        <div className="min-w-0 flex-1">
          <h1 className="truncate font-semibold">{doc.data ? doc.data.title || doc.data.filename : "Document"}</h1>
          {doc.data && (
            <p className="truncate text-xs text-muted">
              {doc.data.filename}
              {doc.data.author && ` · ${doc.data.author}`}
            </p>
          )}
        </div>
        {doc.data && doc.data.status !== "ready" && <StatusBadge doc={doc.data} />}
        {highlight && <Badge tone="warn">cited text highlighted</Badge>}
        <div className="flex items-center gap-1 text-sm">
          <Button aria-label="Previous page" disabled={page <= 1} onClick={() => goTo(page - 1)}>
            ‹
          </Button>
          <span className="px-2 whitespace-nowrap">
            Page {page}
            {total ? ` of ${total}` : ""}
          </span>
          <Button aria-label="Next page" disabled={total !== null && page >= total} onClick={() => goTo(page + 1)}>
            ›
          </Button>
        </div>
        <Button onClick={() => void download()} disabled={!doc.data}>
          Download
        </Button>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto bg-bg px-4 py-6">
        <div className="mx-auto max-w-[900px]">
          <ErrorNote error={doc.error ?? file.error ?? pages.error} />
          {doc.error && (
            <p className="mt-3 text-sm">
              <Link to="/library" className="text-accent hover:underline">
                Back to the library
              </Link>
            </p>
          )}
          {doc.isPending && <Spinner />}
          {isPdf &&
            (file.data ? (
              <Suspense fallback={<Spinner label="Loading viewer" />}>
                <PdfViewer data={file.data} page={page} highlight={highlight} onPageCount={setPdfPages} />
              </Suspense>
            ) : (
              file.isPending && <Spinner label="Downloading PDF" />
            ))}
          {!isPdf && doc.data && (
            <>
              {pages.data?.page_mode === "virtual" && (
                <p className="mb-2 text-xs text-muted">This file has no saved page layout, so pages are approximate (split about every 3,000 characters).</p>
              )}
              {pages.isPending ? <Spinner /> : pageText ? <TextPage text={pageText.text} highlight={highlight} /> : <p className="text-muted">No such page.</p>}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
