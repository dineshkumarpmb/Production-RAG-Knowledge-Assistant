import { describe, expect, it } from "vitest";
import { SseParser } from "./sse";

describe("SseParser", () => {
  it("parses named events and ignores comments (pings)", () => {
    const p = new SseParser();
    const events = p.push(': ping\n\nevent: delta\ndata: {"text":"Hi"}\n\n');
    expect(events).toEqual([{ event: "delta", data: '{"text":"Hi"}' }]);
  });

  it("handles events split across chunks at any point", () => {
    const wire = 'event: sources\r\ndata: {"a":1}\r\n\r\nevent: done\r\ndata: {"b":2}\r\n\r\n';
    for (let cut = 1; cut < wire.length; cut++) {
      const p = new SseParser();
      const events = [...p.push(wire.slice(0, cut)), ...p.push(wire.slice(cut))];
      expect(events.map((e) => e.event)).toEqual(["sources", "done"]);
      expect(events[1]?.data).toBe('{"b":2}');
    }
  });

  it("joins multi-line data and defaults the event name", () => {
    const p = new SseParser();
    expect(p.push("data: one\ndata:two\n\n")).toEqual([{ event: "message", data: "one\ntwo" }]);
  });

  it("does not leak an event name into the next event", () => {
    const p = new SseParser();
    p.push("event: error\n\n"); // no data: dispatches nothing
    expect(p.push("data: x\n\n")).toEqual([{ event: "message", data: "x" }]);
  });
});
