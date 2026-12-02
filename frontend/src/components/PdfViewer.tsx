import { useEffect, useMemo, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";
import { makePdfMarker } from "../lib/highlight";
import { ErrorNote, Spinner } from "./ui";

pdfjs.GlobalWorkerOptions.workerSrc = new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url).toString();

export function PdfViewer({
  data,
  page,
  highlight,
  onPageCount,
}: {
  /** Must keep the same identity across renders: react-pdf caches the loaded document by it
   * (and copies the bytes itself before pdf.js transfers them to its worker). */
  data: Uint8Array;
  page: number;
  highlight: string | null;
  onPageCount: (n: number) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  const [error, setError] = useState<Error | null>(null);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => entry && setWidth(Math.min(entry.contentRect.width, 900)));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const file = useMemo(() => ({ data }), [data]);
  const marker = useMemo(() => makePdfMarker(highlight), [highlight]);

  return (
    <div ref={box} className="w-full">
      {error ? (
        <ErrorNote error={new Error(`Could not display the PDF: ${error.message}`)} />
      ) : (
        // suspense={false}: report loading and errors through the props below rather than
        // suspending to the nearest boundary (which also needs an error boundary).
        <Document
          suspense={false}
          file={file}
          loading={<Spinner label="Loading PDF" />}
          onLoadSuccess={(pdf) => onPageCount(pdf.numPages)}
          onLoadError={setError}
        >
          <Page
            suspense={false}
            pageNumber={page}
            width={width}
            className="mx-auto overflow-hidden rounded-md border border-line bg-white shadow-sm"
            customTextRenderer={marker}
            loading={<Spinner label="Loading page" />}
            onRenderTextLayerSuccess={() => box.current?.querySelector("mark")?.scrollIntoView({ block: "center", behavior: "smooth" })}
          />
        </Document>
      )}
    </div>
  );
}
