import { useEffect, useRef, useState } from "react";
import { formatUsd } from "./ui";
import type { UsageDay } from "../lib/types";

const HEIGHT = 180;
const PAD = { top: 12, right: 8, bottom: 22, left: 52 };
const GAP = 2; // surface gap between neighbouring bars
const RADIUS = 4; // rounded data end; the baseline end stays square
const MAX_BAR = 28; // thin marks, even when there are only a few days

/** "Nice" axis maximum and ticks for a USD scale. */
function ticks(max: number): number[] {
  if (max <= 0) return [0];
  const raw = max / 4;
  const step = [1, 2, 2.5, 5, 10].map((m) => m * 10 ** Math.floor(Math.log10(raw))).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  let v = 0;
  for (; v < max - step * 0.001; v += step) out.push(v);
  out.push(v); // the first tick at or above the maximum
  return out;
}

function barPath(x: number, y: number, w: number, h: number): string {
  const r = Math.min(RADIUS, w / 2, h);
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}

const dayLabel = (iso: string) => new Date(`${iso}T00:00:00Z`).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });

/** Spend per day (one series), with the daily budget as a reference line. */
export function SpendChart({ days, budget }: { days: UsageDay[]; budget: number | null }) {
  const [hover, setHover] = useState<number | null>(null);
  const [width, setWidth] = useState(640);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => el.clientWidth > 0 && setWidth(el.clientWidth);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const max = Math.max(...days.map((d) => d.cost_usd), budget ?? 0);
  const axis = ticks(max);
  const top = axis[axis.length - 1] || 1;
  const plotW = width - PAD.left - PAD.right;
  const plotH = HEIGHT - PAD.top - PAD.bottom;
  const slot = plotW / Math.max(days.length, 1);
  const barW = Math.max(Math.min(slot - GAP, MAX_BAR), 1);
  const y = (v: number) => PAD.top + plotH - (v / top) * plotH;
  const labelEvery = Math.ceil(days.length / 8);
  const active = hover !== null ? days[hover] : null;

  return (
    <div className="relative" ref={box}>
      <svg width={width} height={HEIGHT} role="img" aria-label="Spend per day" onMouseLeave={() => setHover(null)}>
        {axis.map((v) => (
          <g key={v}>
            <line x1={PAD.left} x2={width - PAD.right} y1={y(v)} y2={y(v)} className="stroke-line" strokeWidth={1} />
            <text x={PAD.left - 6} y={y(v)} dy="0.32em" textAnchor="end" className="fill-muted text-[10px] tabular-nums">
              {v === 0 ? "$0" : formatUsd(v)}
            </text>
          </g>
        ))}
        {days.map((d, i) => {
          const h = (d.cost_usd / top) * plotH;
          const x = PAD.left + i * slot + (slot - barW) / 2;
          return (
            <g key={d.date}>
              {h > 0 && <path d={barPath(x, y(d.cost_usd), barW, h)} className="fill-chart" opacity={hover === null || hover === i ? 1 : 0.45} />}
              {/* hit target: the whole column, bigger than the bar */}
              <rect x={PAD.left + i * slot} y={PAD.top} width={slot} height={plotH} fill="transparent" onMouseEnter={() => setHover(i)} />
              {i % labelEvery === 0 && (
                <text x={x + barW / 2} y={HEIGHT - 6} textAnchor="middle" className="fill-muted text-[10px]">
                  {dayLabel(d.date)}
                </text>
              )}
            </g>
          );
        })}
        {budget !== null && (
          <g>
            <line x1={PAD.left} x2={width - PAD.right} y1={y(budget)} y2={y(budget)} className="stroke-fg" strokeWidth={1} strokeDasharray="4 3" />
            {/* halo in the surface colour keeps the label readable where it crosses a bar */}
            <text x={PAD.left + 4} y={y(budget) - 4} className="fill-fg stroke-surface text-[10px]" strokeWidth={3} paintOrder="stroke">
              daily budget {formatUsd(budget)}
            </text>
          </g>
        )}
      </svg>
      {active && hover !== null && (
        <div
          role="tooltip"
          className="pointer-events-none absolute top-0 z-10 rounded-md border border-line bg-surface px-3 py-2 text-xs shadow-md"
          style={{ left: Math.min(PAD.left + hover * slot + slot, width - 170) }}
        >
          <p className="font-medium">{dayLabel(active.date)}</p>
          <p className="tabular-nums">{formatUsd(active.cost_usd)} · {active.questions} questions</p>
          {(active.not_found > 0 || active.errors > 0) && (
            <p className="text-muted tabular-nums">
              {active.not_found} not found · {active.errors} failed
            </p>
          )}
        </div>
      )}
    </div>
  );
}
