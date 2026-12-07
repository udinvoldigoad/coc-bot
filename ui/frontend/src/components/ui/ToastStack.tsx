import { CheckCircle, Info, Warning, X, XCircle } from "@phosphor-icons/react";
import type { ToastItem } from "../../types/api";

interface ToastStackProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastStack({ toasts, onDismiss }: ToastStackProps) {
  if (toasts.length === 0) return null;

  return (
    <div className="pointer-events-none fixed right-5 bottom-5 z-50 flex w-80 flex-col gap-2">
      {toasts.map((toast) => {
        const toneStyles =
          toast.tone === "success"
            ? {
                border: "border-[#22C55E]/35",
                icon: <CheckCircle size={16} weight="duotone" className="text-[#22C55E]" />,
              }
            : toast.tone === "warning"
              ? {
                  border: "border-[#F59E0B]/35",
                  icon: <Warning size={16} weight="duotone" className="text-[#F59E0B]" />,
                }
              : toast.tone === "error"
                ? {
                    border: "border-[#EF4444]/40",
                    icon: <XCircle size={16} weight="duotone" className="text-[#EF4444]" />,
                  }
                : {
                    border: "border-[#D9A441]/35",
                    icon: <Info size={16} weight="duotone" className="text-[#D9A441]" />,
                  };

        return (
          <div
            key={toast.id}
            className={`pointer-events-auto flex items-start gap-2.5 rounded-[6px] border ${toneStyles.border} bg-[#111419] px-3.5 py-3 shadow-lg`}
          >
            <div className="mt-0.5 shrink-0">{toneStyles.icon}</div>
            <div className="min-w-0 flex-1">
              <div className="text-xs font-semibold text-[#F1F5F9]">{toast.title}</div>
              {toast.detail && (
                <div className="mt-0.5 break-words text-[11px] leading-relaxed text-[#94A3B8]">
                  {toast.detail}
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              className="shrink-0 rounded-[4px] p-0.5 text-[#64748B] hover:text-[#F1F5F9]"
              aria-label="Dismiss notification"
            >
              <X size={13} />
            </button>
          </div>
        );
      })}
    </div>
  );
}
