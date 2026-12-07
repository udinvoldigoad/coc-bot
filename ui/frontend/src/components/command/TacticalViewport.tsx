import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowsOut,
  Camera,
  CrosshairSimple,
  Eye,
  Monitor,
  WarningCircle,
} from "@phosphor-icons/react";
import { api, ApiError } from "../../lib/api";
import { FullscreenImageModal } from "../ui/FullscreenImageModal";

interface TacticalViewportProps {
  liveOverlayPath: string | null;
  fallbackOverlayPath: string | null;
  fallbackOverlayLabel?: string;
  overlayVersion: number;
  adbConnected: boolean;
}

type ViewportTab = "overlay" | "mirror";
type RefreshRate = 0 | 2000 | 5000;
const ZOOM_OPTIONS = [1, 1.5, 2] as const;

export function TacticalViewport({
  liveOverlayPath,
  fallbackOverlayPath,
  fallbackOverlayLabel,
  overlayVersion,
  adbConnected,
}: TacticalViewportProps) {
  const [viewMode, setViewMode] = useState<ViewportTab>("overlay");
  const [zoom, setZoom] = useState<(typeof ZOOM_OPTIONS)[number]>(1);
  const [fullscreenOpen, setFullscreenOpen] = useState(false);

  // Screen mirror state
  const [mirrorUrl, setMirrorUrl] = useState<string | null>(null);
  const [mirrorCapturedAt, setMirrorCapturedAt] = useState<number | null>(null);
  const [mirrorLoading, setMirrorLoading] = useState(false);
  const [mirrorError, setMirrorError] = useState<string | null>(null);
  const [refreshMs, setRefreshMs] = useState<RefreshRate>(0);

  const mirrorUrlRef = useRef<string | null>(null);

  const activeOverlayPath = liveOverlayPath || fallbackOverlayPath;
  const isUsingFallback = !liveOverlayPath && Boolean(fallbackOverlayPath);
  const overlaySrc = activeOverlayPath
    ? api.getDebugImageUrl(activeOverlayPath, overlayVersion)
    : null;

  const captureMirror = useCallback(async (force: boolean) => {
    setMirrorLoading(true);
    try {
      const { url, capturedAt } = await api.fetchScreenshotBlob(force);
      if (mirrorUrlRef.current) {
        URL.revokeObjectURL(mirrorUrlRef.current);
      }
      mirrorUrlRef.current = url;
      setMirrorUrl(url);
      setMirrorCapturedAt(capturedAt);
      setMirrorError(null);
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.detail
          : "Unable to fetch read-only device frame";
      setMirrorError(message);
    } finally {
      setMirrorLoading(false);
    }
  }, []);

  // Capture once when entering mirror mode if no image yet
  useEffect(() => {
    if (viewMode === "mirror" && !mirrorUrlRef.current) {
      void captureMirror(false);
    }
  }, [viewMode, captureMirror]);

  // Auto-refresh interval when in mirror mode
  useEffect(() => {
    if (viewMode !== "mirror" || refreshMs === 0) return;
    const id = window.setInterval(() => {
      void captureMirror(false);
    }, refreshMs);
    return () => window.clearInterval(id);
  }, [viewMode, refreshMs, captureMirror]);

  // Cleanup object URL on unmount
  useEffect(() => {
    return () => {
      if (mirrorUrlRef.current) {
        URL.revokeObjectURL(mirrorUrlRef.current);
      }
    };
  }, []);

  const currentImageSrc = viewMode === "overlay" ? overlaySrc : mirrorUrl;
  const currentTitle =
    viewMode === "overlay"
      ? isUsingFallback
        ? `Tactical Overlay — ${fallbackOverlayLabel || "Latest Match"}`
        : "Tactical Overlay — Active Session"
      : "Live Screen Mirror (Read-Only · 0 Taps)";

  const capturedLabel = mirrorCapturedAt
    ? new Date(mirrorCapturedAt).toLocaleTimeString("en-GB", { hour12: false })
    : "--:--:--";

  return (
    <section className="flex flex-col rounded-[6px] border border-[#232933] bg-[#111419]">
      {/* Viewport Header Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232933] px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          {/* Segmented Switcher */}
          <div className="inline-flex rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
            <button
              type="button"
              onClick={() => setViewMode("overlay")}
              className={`inline-flex items-center gap-1.5 rounded-[3px] px-2.5 py-1 text-xs font-medium transition-colors ${
                viewMode === "overlay"
                  ? "bg-[#171B22] text-[#F1F5F9] border border-[#313A47]"
                  : "border border-transparent text-[#94A3B8] hover:text-[#F1F5F9]"
              }`}
            >
              <CrosshairSimple
                size={14}
                className={viewMode === "overlay" ? "text-[#D9A441]" : ""}
              />
              Tactical Overlay
            </button>
            <button
              type="button"
              onClick={() => setViewMode("mirror")}
              className={`inline-flex items-center gap-1.5 rounded-[3px] px-2.5 py-1 text-xs font-medium transition-colors ${
                viewMode === "mirror"
                  ? "bg-[#171B22] text-[#F1F5F9] border border-[#313A47]"
                  : "border border-transparent text-[#94A3B8] hover:text-[#F1F5F9]"
              }`}
            >
              <Monitor
                size={14}
                className={viewMode === "mirror" ? "text-[#38BDF8]" : ""}
              />
              Live Screen Mirror
            </button>
          </div>

          {viewMode === "overlay" && isUsingFallback && (
            <span className="hidden rounded-[3px] border border-[#D9A441]/30 bg-[#D9A441]/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#D9A441] sm:inline">
              LATEST RECORDED
            </span>
          )}

          {viewMode === "mirror" && (
            <span className="inline-flex items-center gap-1 rounded-[3px] border border-[#22C55E]/35 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[10px] font-semibold tracking-wide text-[#22C55E]">
              <Eye size={12} weight="duotone" />
              READ-ONLY · 0 TAPS
            </span>
          )}
        </div>

        {/* Right Controls */}
        <div className="flex items-center gap-2">
          {viewMode === "overlay" ? (
            <div className="flex items-center rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
              {ZOOM_OPTIONS.map((z) => (
                <button
                  key={z}
                  type="button"
                  onClick={() => setZoom(z)}
                  className={`rounded-[3px] px-2 py-0.5 font-mono text-[11px] tabular-nums transition-colors ${
                    zoom === z
                      ? "bg-[#D9A441]/15 text-[#D9A441]"
                      : "text-[#94A3B8] hover:text-[#F1F5F9]"
                  }`}
                >
                  {z}x
                </button>
              ))}
            </div>
          ) : (
            <div className="flex items-center gap-1.5">
              <div className="flex items-center rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
                {(
                  [
                    { label: "Off", val: 0 },
                    { label: "2s", val: 2000 },
                    { label: "5s", val: 5000 },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => setRefreshMs(opt.val)}
                    className={`rounded-[3px] px-2 py-0.5 font-mono text-[11px] tabular-nums transition-colors ${
                      refreshMs === opt.val
                        ? "bg-[#38BDF8]/15 text-[#38BDF8]"
                        : "text-[#94A3B8] hover:text-[#F1F5F9]"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => void captureMirror(true)}
                disabled={mirrorLoading}
                className="inline-flex items-center gap-1 rounded-[4px] border border-[#232933] bg-[#171B22] px-2.5 py-1 text-[11px] font-medium text-[#E2E8F0] transition-colors hover:border-[#313A47] hover:bg-[#1D222B] disabled:opacity-45"
              >
                <Camera size={13} />
                {mirrorLoading ? "Capturing..." : "Snapshot"}
              </button>
            </div>
          )}

          <button
            type="button"
            disabled={!currentImageSrc}
            onClick={() => setFullscreenOpen(true)}
            className="inline-flex items-center gap-1 rounded-[4px] border border-[#232933] bg-[#171B22] px-2 py-1 text-[11px] font-medium text-[#CBD5E1] transition-colors hover:border-[#313A47] hover:text-[#F1F5F9] disabled:cursor-not-allowed disabled:opacity-40"
            title="Open fullscreen inspection"
          >
            <ArrowsOut size={13} />
            <span className="hidden sm:inline">Expand</span>
          </button>
        </div>
      </div>

      {/* Viewport Canvas with Forged Gold Tactical Corner Brackets */}
      <div className="p-3">
        <div className="tactical-frame rounded-[4px] border border-[#232933] bg-[#080A0D]">
          <div className="tactical-frame-inner relative aspect-[20/9] max-h-[380px] w-full overflow-auto">
            {viewMode === "overlay" ? (
              overlaySrc ? (
                <button
                  type="button"
                  onClick={() => setFullscreenOpen(true)}
                  className="flex min-h-full w-full cursor-zoom-in items-center justify-center bg-[#080A0D] p-1 focus:outline-none"
                  title="Click to inspect fullscreen"
                >
                  <img
                    src={overlaySrc}
                    alt="Tactical battle overlay"
                    style={{
                      width: `${zoom * 100}%`,
                      maxWidth: zoom === 1 ? "100%" : "none",
                    }}
                    className="block h-auto max-h-[372px] object-contain"
                  />
                </button>
              ) : (
                <div className="tactical-grid-bg flex h-full min-h-[240px] flex-col items-center justify-center gap-2 px-6 text-center">
                  <CrosshairSimple size={28} weight="duotone" className="text-[#313A47]" />
                  <div className="text-xs font-medium text-[#94A3B8]">
                    No tactical overlay captured yet
                  </div>
                  <p className="max-w-sm text-[11px] text-[#64748B]">
                    Launch a Dry-Run or Live battle to stream real-time vision detections, spawn
                    points, and action markers here.
                  </p>
                </div>
              )
            ) : mirrorError && !mirrorUrl ? (
              <div className="tactical-grid-bg flex h-full min-h-[240px] flex-col items-center justify-center gap-2 px-6 text-center">
                <WarningCircle size={28} weight="duotone" className="text-[#EF4444]/80" />
                <div className="text-xs font-medium text-[#FCA5A5]">
                  {adbConnected ? "Snapshot failed" : "Device disconnected"}
                </div>
                <p className="max-w-sm font-mono text-[11px] text-[#94A3B8]">{mirrorError}</p>
                <button
                  type="button"
                  onClick={() => void captureMirror(true)}
                  className="mt-1 rounded-[4px] border border-[#313A47] bg-[#171B22] px-3 py-1 text-xs font-medium text-[#F1F5F9] hover:bg-[#1D222B]"
                >
                  Retry Capture
                </button>
              </div>
            ) : mirrorUrl ? (
              <button
                type="button"
                onClick={() => setFullscreenOpen(true)}
                className="flex min-h-full w-full cursor-zoom-in items-center justify-center bg-[#080A0D] p-1 focus:outline-none"
                title="Click to inspect fullscreen"
              >
                <img
                  src={mirrorUrl}
                  alt="Read-only ADB device screen mirror"
                  className="block max-h-[372px] w-full object-contain"
                />
              </button>
            ) : (
              <div className="tactical-grid-bg flex h-full min-h-[240px] flex-col items-center justify-center gap-2">
                <Monitor size={24} className="text-[#64748B]" />
                <span className="font-mono text-xs text-[#94A3B8]">
                  Requesting read-only frame...
                </span>
              </div>
            )}
          </div>
        </div>

        {/* Bottom Viewport Metadata Bar */}
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#64748B]">
          <span className="truncate">
            {viewMode === "overlay"
              ? activeOverlayPath || "Waiting for overlay frame"
              : mirrorError
                ? `Last error: ${mirrorError}`
                : "ADB screencap stream · zero touch inputs"}
          </span>
          <span className="tabular-nums text-[#94A3B8]">
            {viewMode === "overlay" ? `ZOOM ${zoom}x` : `FRAME ${capturedLabel}`}
          </span>
        </div>
      </div>

      <FullscreenImageModal
        open={fullscreenOpen}
        src={currentImageSrc}
        title={currentTitle}
        subtitle={
          viewMode === "overlay"
            ? activeOverlayPath || undefined
            : `Captured at ${capturedLabel}`
        }
        onClose={() => setFullscreenOpen(false)}
      />
    </section>
  );
}
