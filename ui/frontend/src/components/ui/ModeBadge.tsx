import { CastleTurret, Hammer } from "@phosphor-icons/react";
import { formatModeLabel, formatModeShort, normalizeMode } from "../../lib/format";

interface ModeBadgeProps {
  mode: string | null | undefined;
  compact?: boolean;
}

export function ModeBadge({ mode, compact = false }: ModeBadgeProps) {
  const norm = normalizeMode(mode);

  if (norm === "builder") {
    return (
      <span className="inline-flex items-center gap-1 rounded-[4px] border border-[#38BDF8]/30 bg-[#38BDF8]/10 px-1.5 py-0.5 text-[11px] font-medium tracking-wide text-[#38BDF8]">
        <Hammer size={12} weight="regular" />
        {compact ? formatModeShort(mode) : formatModeLabel(mode)}
      </span>
    );
  }

  if (norm === "home") {
    return (
      <span className="inline-flex items-center gap-1 rounded-[4px] border border-[#D9A441]/30 bg-[#D9A441]/10 px-1.5 py-0.5 text-[11px] font-medium tracking-wide text-[#D9A441]">
        <CastleTurret size={12} weight="regular" />
        {compact ? formatModeShort(mode) : formatModeLabel(mode)}
      </span>
    );
  }

  return (
    <span className="inline-flex items-center rounded-[4px] border border-[#232933] bg-[#171B22] px-1.5 py-0.5 text-[11px] font-medium text-[#94A3B8]">
      {compact ? "--" : "Unknown"}
    </span>
  );
}
