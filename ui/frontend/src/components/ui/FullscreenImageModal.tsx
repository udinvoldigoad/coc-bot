import { useEffect, useState } from "react";
import { MagnifyingGlassMinus, MagnifyingGlassPlus, X } from "@phosphor-icons/react";

interface FullscreenImageModalProps {
  open: boolean;
  src: string | null;
  title: string;
  subtitle?: string;
  onClose: () => void;
}

const ZOOM_LEVELS = [1, 1.5, 2] as const;

export function FullscreenImageModal({
  open,
  src,
  title,
  subtitle,
  onClose,
}: FullscreenImageModalProps) {
  const [zoom, setZoom] = useState<(typeof ZOOM_LEVELS)[number]>(1);

  useEffect(() => {
    if (open) setZoom(1);
  }, [open, src]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open || !src) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col bg-[#07090C]/95"
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div className="flex h-13 shrink-0 items-center justify-between border-b border-[#232933] bg-[#111419] px-5">
        <div className="min-w-0">
          <div className="truncate text-sm font-semibold text-[#F1F5F9]">{title}</div>
          {subtitle && (
            <div className="truncate font-mono text-[11px] tabular-nums text-[#94A3B8]">
              {subtitle}
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <div className="flex items-center rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
            {ZOOM_LEVELS.map((level) => (
              <button
                key={level}
                type="button"
                onClick={() => setZoom(level)}
                className={`rounded-[3px] px-2 py-1 font-mono text-xs tabular-nums transition-colors ${
                  zoom === level
                    ? "bg-[#D9A441]/15 text-[#D9A441]"
                    : "text-[#94A3B8] hover:text-[#F1F5F9]"
                }`}
              >
                {level}x
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => setZoom((z) => (z === 2 ? 1.5 : z === 1.5 ? 1 : 1))}
            className="rounded-[4px] border border-[#232933] bg-[#171B22] p-1.5 text-[#94A3B8] hover:border-[#313A47] hover:text-[#F1F5F9]"
            title="Zoom out"
          >
            <MagnifyingGlassMinus size={15} />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => (z === 1 ? 1.5 : z === 1.5 ? 2 : 2))}
            className="rounded-[4px] border border-[#232933] bg-[#171B22] p-1.5 text-[#94A3B8] hover:border-[#313A47] hover:text-[#F1F5F9]"
            title="Zoom in"
          >
            <MagnifyingGlassPlus size={15} />
          </button>
          <button
            type="button"
            onClick={onClose}
            className="ml-2 rounded-[4px] border border-[#232933] bg-[#171B22] px-2.5 py-1.5 text-xs font-medium text-[#F1F5F9] hover:border-[#313A47] hover:bg-[#1D222B]"
          >
            <span className="inline-flex items-center gap-1.5">
              <X size={14} />
              Close
            </span>
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-auto p-6">
        <div className="flex min-h-full items-center justify-center">
          <div className="tactical-frame inline-block border border-[#232933] bg-[#0B0D10]">
            <div className="tactical-frame-inner">
              <img
                src={src}
                alt={title}
                style={{
                  width: `${zoom * 100}%`,
                  maxWidth: zoom === 1 ? "min(92vw, 1520px)" : "none",
                }}
                className="block h-auto select-none object-contain"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
