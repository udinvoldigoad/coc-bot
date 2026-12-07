interface SwitchToggleProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  sublabel?: string;
  disabled?: boolean;
  accent?: "gold" | "cyan" | "emerald";
}

export function SwitchToggle({
  checked,
  onChange,
  label,
  sublabel,
  disabled = false,
  accent = "gold",
}: SwitchToggleProps) {
  const trackActive =
    accent === "cyan"
      ? "bg-[#38BDF8]"
      : accent === "emerald"
        ? "bg-[#22C55E]"
        : "bg-[#D9A441]";

  return (
    <div className="flex items-center justify-between gap-3 py-1">
      <div className="min-w-0">
        <div className="text-xs font-medium text-[#E2E8F0]">{label}</div>
        {sublabel && <div className="font-mono text-[11px] text-[#64748B]">{sublabel}</div>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-[4px] border transition-colors focus:outline-none focus-visible:ring-1 focus-visible:ring-[#D9A441] disabled:cursor-not-allowed disabled:opacity-45 ${
          checked
            ? `${trackActive} border-transparent`
            : "border-[#313A47] bg-[#0B0D10]"
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 rounded-[2px] transition-transform ${
            checked
              ? "translate-x-[18px] bg-[#0B0D10]"
              : "translate-x-[2px] bg-[#94A3B8]"
          }`}
        />
      </button>
    </div>
  );
}
