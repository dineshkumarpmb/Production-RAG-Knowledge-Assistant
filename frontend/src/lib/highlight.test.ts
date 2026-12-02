import { describe, expect, it } from "vitest";
import { findQuote, makePdfMarker } from "./highlight";

describe("findQuote", () => {
  it("matches across different whitespace and case", () => {
    const text = "Intro.\nHotels in Paris are\n  capped at EUR 200 per night. Done.";
    const at = findQuote(text, "hotels in paris are capped at EUR 200 per night.");
    expect(at).not.toBeNull();
    expect(text.slice(...at!)).toBe("Hotels in Paris are\n  capped at EUR 200 per night.");
  });

  it("treats regex characters literally", () => {
    expect(findQuote("cost (net) is $5.00+", "(net) is $5.00+")).toEqual([5, 20]);
    expect(findQuote("abc", "a.c")).toBeNull();
  });
});

describe("makePdfMarker", () => {
  const mark = makePdfMarker("Hotels in Paris are capped at EUR 200 per night.");

  it("marks lines that are part of the quote", () => {
    expect(mark({ str: "capped at EUR 200 per night." })).toBe("<mark>capped at EUR 200 per night.</mark>");
    expect(mark({ str: "Something else entirely" })).toBe("Something else entirely");
  });

  it("does not mark tiny fragments of a long quote", () => {
    expect(mark({ str: "in" })).toBe("in");
  });

  it("escapes HTML in document text", () => {
    expect(makePdfMarker("x")({ str: "<img src=x onerror=alert(1)>" })).toBe(
      "&lt;img src=x onerror=alert(1)&gt;",
    );
    expect(makePdfMarker("a <b> tag here")({ str: "a <b> tag here" })).toBe("<mark>a &lt;b&gt; tag here</mark>");
  });
});
