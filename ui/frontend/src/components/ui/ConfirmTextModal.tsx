import { useEffect, useState } from "react";
import { WarningOctagon, X } from "@phosphor-icons/react";

interface ConfirmTextModalProps {
  open: boolean;
  title: string;
  description: string;
  requiredText: string;
  confirmLabel: string;
  summaryRows?: Array<{ label: string; value: string }>;
  busy?: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}

export function ConfirmTextModal({
  open,
  title,
  description,
  requiredText,
  confirmLabel,
  summaryRows,
  busy = false,
  onCancel,
  onConfirm,
}: ConfirmTextModalProps) {
  const [typed, setTyped] = useState("");

  useEffect(() => {
    if (open) {
      setTyped("");
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) {
        onCancel();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, busy, onCancel]);

  if (!open) return null;

  const isMatched = typed === requiredText;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="confirm-modal-title"
    >
      <div className="w-full max-w-md rounded-[6px] border border-[#EF4444]/40 bg-[#111419] shadow-2xl">
        <div className="flex items-start justify-between border-b border-[#232933] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-[4px] border border-[#EF4444]/35 bg-[#EF4444]/10 text-[#EF4444]">
              <WarningOctagon size={18} weight="duotone" />
            </div>
            <div>
              <h2 id="confirm-modal-title" className="text-sm font-semibold text-[#F1F5F9]">
                {title}
              </h2>
              <p className="text-xs text-[#94A3B8]">Explicit operator confirmation required</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onCancel}
            disabled={busy}
            className="rounded-[4px] p-1 text-[#94A3B8] transition-colors hover:bg-[#1D222B] hover:text-[#F1F5F9] disabled:opacity-40"
            aria-label="Close modal"
          >
            <X size={16} />
          </button>
        </div>

        <div className="space-y-4 px-5 py-4">
          <p className="text-xs leading-relaxed text-[#CBD5E1]">{description}</p>

          {summaryRows && summaryRows.length > 0 && (
            <div className="divide-y divide-[#232933] rounded-[4px] border border-[#232933] bg-[#0B0D10]">
              {summaryRows.map((row) => (
                <div
                  key={row.label}
                  className="flex items-center justify-between px-3 py-2 text-xs"
                >
                  <span className="text-[#64748B]">{row.label}</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{row.value}</span>
                </div>
              ))}
            </div>
          )}

          <div className="space-y-1.5">
            <label
              htmlFor="confirm-text-input"
              className="block text-xs font-medium text-[#CBD5E1]"
            >
              Type{" "}
              <code className="rounded-[2px] border border-[#EF4444]/35 bg-[#EF4444]/10 px-1.5 py-0.5 font-mono text-xs font-semibold text-[#EF4444]">
                {requiredText}
              </code>{" "}
              to unlock action
            </label>
            <input
              id="confirm-text-input"
              type="text"
              autoFocus
              autoComplete="off"
              value={typed}
              onChange={(e) => setTyped(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && isMatched && !busy) {
                  onConfirm();
                }
              }}
              placeholder={requiredText}
              className="w-full rounded-[4px] border border-[#313A47] bg-[#0B0D10] px-3 py-2 font-mono text-sm text-[#F1F5F9] placeholder:text-[#64748B] focus:border-[#EF4444] focus:outline-none"
            />
          </div>
        </div>

        <div className="flex items-center justify-end gap-2.5 border-t border-[#232933] px-5 py-3.5">
          <button
            type="button"
            onClick={onCancel}
            disabled={busy}
            className="rounded-[4px] border border-[#232933] bg-[#171B22] px-3.5 py-1.5 text-xs font-medium text-[#CBD5E1] transition-colors hover:border-[#313A47] hover:bg-[#1D222B] disabled:opacity-40"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            disabled={!isMatched || busy}
            className="rounded-[4px] bg-[#EF4444] px-4 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[#DC2626] active:scale-[0.98] disabled:cursor-not-allowed disabled:bg-[#EF4444]/25 disabled:text-[#F1F5F9]/40"
          >
            {busy ? "Processing..." : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
