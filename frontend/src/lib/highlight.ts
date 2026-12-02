// Finding a cited quote in page text. The quote comes from the chunk text, which went through
// the same clean-up as the page text, but whitespace and line breaks can differ.

const norm = (s: string) => s.toLowerCase().replace(/\s+/g, " ").trim();
const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** [start, end) of the quote in `text`, matching across any whitespace. Long quotes are
 * matched on their first 40 words (a citation may run onto the next page). */
export function findQuote(text: string, quote: string | null | undefined): [number, number] | null {
  const words = (quote ?? "").split(/\s+/).filter(Boolean).slice(0, 40);
  if (words.length === 0) return null;
  const match = new RegExp(words.map(escapeRe).join("\\s+"), "i").exec(text);
  return match ? [match.index, match.index + match[0].length] : null;
}

const escapeHtml = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/**
 * For react-pdf's customTextRenderer: pdf.js splits a page into text items (usually a line
 * each). An item is marked when it is part of the quote. Very short items ("the", "1.") are
 * only marked for a short quote, or they would light up all over the page.
 * Returns HTML, so the item text is escaped.
 */
export function makePdfMarker(quote: string | null | undefined): (item: { str: string }) => string {
  const q = norm(quote ?? "");
  return ({ str }) => {
    const s = norm(str);
    const safe = escapeHtml(str);
    if (!q || !s) return safe;
    if ((s.length >= 12 || q.length < 24) && q.includes(s)) return `<mark>${safe}</mark>`;
    if (q.length >= 8 && s.includes(q)) {
      const at = str.toLowerCase().indexOf(quote!.trim().toLowerCase());
      if (at >= 0) {
        const end = at + quote!.trim().length;
        return `${escapeHtml(str.slice(0, at))}<mark>${escapeHtml(str.slice(at, end))}</mark>${escapeHtml(str.slice(end))}`;
      }
      return `<mark>${safe}</mark>`;
    }
    return safe;
  };
}
