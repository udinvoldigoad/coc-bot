import { Star } from "@phosphor-icons/react";
import { normalizeMode } from "../../lib/format";

interface StarsRatingProps {
  stars: number | null | undefined;
  mode?: string | null;
  maxStars?: number;
  size?: number;
  showNumeric?: boolean;
}

export function StarsRating({
  stars,
  mode,
  maxStars,
  size = 14,
  showNumeric = true,
}: StarsRatingProps) {
  const max = maxStars ?? (normalizeMode(mode) === "builder" ? 6 : 3);
  if (stars === null || stars === undefined) {
    return <span className="font-mono text-xs tabular-nums text-[#64748B]">--</span>;
  }

  const clamped = Math.max(0, Math.min(max, Math.round(stars)));

  return (
    <div className="inline-flex items-center gap-1.5">
      <div className="inline-flex items-center gap-0.5" aria-label={`${clamped} of ${max} stars`}>
        {Array.from({ length: max }).map((_, idx) => {
          const filled = idx < clamped;
          return (
            <Star
              key={idx}
              size={size}
              weight={filled ? "fill" : "regular"}
              className={filled ? "text-[#D9A441]" : "text-[#313A47]"}
            />
          );
        })}
      </div>
      {showNumeric && (
        <span className="font-mono text-xs tabular-nums text-[#94A3B8]">
          {clamped}/{max}
        </span>
      )}
    </div>
  );
}
