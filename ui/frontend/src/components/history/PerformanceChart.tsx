import { useMemo, useState } from "react";
import { formatModeShort, formatPct, formatTimestampShort, normalizeMode } from "../../lib/format";
import type { HistoryItem } from "../../types/api";

interface PerformanceChartProps {
  items: HistoryItem[];
  onSelectItem: (item: HistoryItem) => void;
}

export function PerformanceChart({ items, onSelectItem }: PerformanceChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  // Show chronological order (oldest -> newest), capped at latest 40 matches for legibility
  const points = useMemo(() => {
    const ordered = [...items].reverse().slice(-40);
    return ordered.map((item, idx) => {
      const mode = normalizeMode(item.mode);
      const maxStars = mode === "builder" ? 6 : 3;
      const pct = Math.max(0, Math.min(100, item.destruction_pct ?? 0));
      const starPct =
        item.stars !== null && item.stars !== undefined
          ? Math.max(0, Math.min(100, (item.stars / maxStars) * 100))
          : 0;
      return {
        idx,
        item,
        mode,
        maxStars,
        pct,
        starPct,
      };
    });
  }, [items]);

  if (points.length === 0) {
    return (
      <div className="flex h-[210px] items-center justify-center rounded-[6px] border border-[#232933] bg-[#111419] text-xs text-[#64748B]">
        No match telemetry available for trend visualization.
      </div>
    );
  }

  const width = 920;
  const height = 210;
  const padLeft = 40;
  const padRight = 18;
  const padTop = 18;
  const padBottom = 26;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const slotW = plotW / Math.max(1, points.length);
  const barW = Math.max(6, Math.min(34, slotW * 0.45));

  const xCenter = (i: number) => padLeft + slotW * i + slotW / 2;
  const yVal = (pct: number) => padTop + plotH * (1 - pct / 100);

  const starPolyline = points
    .map((p, i) => `${xCenter(i).toFixed(1)},${yVal(p.starPct).toFixed(1)}`)
    .join(" ");

  const hovered = hoveredIdx !== null ? points[hoveredIdx] : null;

  return (
    <section className="rounded-[6px] border border-[#232933] bg-[#111419] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <h2 className="text-xs font-semibold text-[#F1F5F9]">
            Battle Performance Trend
          </h2>
          <span className="font-mono text-[10px] tabular-nums text-[#64748B]">
            LAST {points.length} MATCHES
          </span>
        </div>

        {/* Legend / Active Hover Readout */}
        <div className="flex flex-wrap items-center gap-3 font-mono text-[10px]">
          {hovered ? (
            <div className="flex items-center gap-2.5 rounded-[4px] border border-[#313A47] bg-[#0B0D10] px-2.5 py-1 tabular-nums">
              <span className="text-[#94A3B8]">
                {formatTimestampShort(hovered.item.timestamp)}
              </span>
              <span
                className={
                  hovered.mode === "builder" ? "text-[#38BDF8]" : "text-[#D9A441]"
                }
              >
                {formatModeShort(hovered.item.mode)}
              </span>
              <span className="text-[#F1F5F9]">
                {formatPct(hovered.item.destruction_pct, 0)}
              </span>
              <span className="text-[#D9A441]">
                {hovered.item.stars ?? 0}/{hovered.maxStars} STARS
              </span>
            </div>
          ) : (
            <>
              <span className="inline-flex items-center gap-1.5 text-[#94A3B8]">
                <span className="h-2.5 w-2.5 rounded-[2px] bg-[#38BDF8]/65" />
                BB Destruction %
              </span>
              <span className="inline-flex items-center gap-1.5 text-[#94A3B8]">
                <span className="h-2.5 w-2.5 rounded-[2px] bg-[#D9A441]/65" />
                HV Destruction %
              </span>
              <span className="inline-flex items-center gap-1.5 text-[#94A3B8]">
                <span className="h-0.5 w-3.5 bg-[#D9A441]" />
                Star Ratio
              </span>
            </>
          )}
        </div>
      </div>

      <div className="w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-[200px] w-full min-w-[540px]"
          role="img"
          aria-label="Destruction percentage and star performance chart"
        >
          {/* Horizontal gridlines */}
          {[0, 25, 50, 75, 100].map((tick) => {
            const y = yVal(tick);
            return (
              <g key={tick}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="#232933"
                  strokeWidth={1}
                  strokeDasharray={tick === 0 ? undefined : "3 3"}
                />
                <text
                  x={padLeft - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fill="#64748B"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {tick}%
                </text>
              </g>
            );
          })}

          {/* Destruction % Bars */}
          {points.map((p, i) => {
            const x = xCenter(i) - barW / 2;
            const y = yVal(p.pct);
            const h = Math.max(1, padTop + plotH - y);
            const isHovered = hoveredIdx === i;
            const fill =
              p.mode === "builder"
                ? isHovered
                  ? "rgba(56, 189, 248, 0.85)"
                  : "rgba(56, 189, 248, 0.42)"
                : isHovered
                  ? "rgba(217, 164, 65, 0.85)"
                  : "rgba(217, 164, 65, 0.42)";

            return (
              <g
                key={p.item.id || i}
                className="cursor-pointer"
                onMouseEnter={() => setHoveredIdx(i)}
                onMouseLeave={() => setHoveredIdx(null)}
                onClick={() => onSelectItem(p.item)}
              >
                {/* Invisible wider hit zone */}
                <rect
                  x={padLeft + slotW * i}
                  y={padTop}
                  width={slotW}
                  height={plotH}
                  fill={isHovered ? "rgba(255,255,255,0.03)" : "transparent"}
                />
                <rect x={x} y={y} width={barW} height={h} rx={2} fill={fill} />
              </g>
            );
          })}

          {/* Star Ratio Polyline */}
          {points.length > 1 && (
            <polyline
              fill="none"
              stroke="#D9A441"
              strokeWidth={1.75}
              strokeLinejoin="round"
              strokeLinecap="round"
              points={starPolyline}
              className="pointer-events-none"
            />
          )}

          {/* Star Ratio Nodes */}
          {points.map((p, i) => {
            const isHovered = hoveredIdx === i;
            return (
              <circle
                key={`pt-${p.item.id || i}`}
                cx={xCenter(i)}
                cy={yVal(p.starPct)}
                r={isHovered ? 4 : 2.5}
                fill={isHovered ? "#F1F5F9" : "#D9A441"}
                stroke="#0B0D10"
                strokeWidth={1.25}
                className="pointer-events-none"
              />
            );
          })}

          {/* Sparse X-axis labels */}
          {points.map((p, i) => {
            const step = Math.max(1, Math.ceil(points.length / 8));
            if (i !== 0 && i !== points.length - 1 && i % step !== 0) return null;
            return (
              <text
                key={`lbl-${p.item.id || i}`}
                x={xCenter(i)}
                y={height - 7}
                textAnchor="middle"
                fill="#64748B"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                #{i + 1}
              </text>
            );
          })}
        </svg>
      </div>
    </section>
  );
}
