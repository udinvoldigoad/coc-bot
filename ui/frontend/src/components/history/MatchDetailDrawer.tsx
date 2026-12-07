import { useEffect, useMemo, useState } from "react";
import {
  ArrowsLeftRight,
  ArrowsOut,
  Check,
  Code,
  Copy,
  ListBullets,
  ShieldWarning,
  X,
} from "@phosphor-icons/react";
import { api } from "../../lib/api";
import { formatPct, formatSec, formatTimestampShort } from "../../lib/format";
import type { HistoryItem } from "../../types/api";
import { FullscreenImageModal } from "../ui/FullscreenImageModal";
import { ModeBadge } from "../ui/ModeBadge";
import { StarsRating } from "../ui/StarsRating";

interface MatchDetailDrawerProps {
  item: HistoryItem | null;
  onClose: () => void;
}

interface NormalizedAction {
  t_ms: number | null;
  unit: string;
  type: string;
  pos: string;
  note: string;
  stage?: string;
}

function unwrapDetailPayload(detail: Record<string, unknown> | null): Record<string, unknown> | null {
  if (!detail) return null;
  if (detail.data && typeof detail.data === "object" && !Array.isArray(detail.data)) {
    return detail.data as Record<string, unknown>;
  }
  return detail;
}

function extractTimeline(rawDetail: Record<string, unknown> | null): NormalizedAction[] {
  const detail = unwrapDetailPayload(rawDetail);
  if (!detail) return [];
  const results: NormalizedAction[] = [];

  const pushList = (list: unknown, stageLabel?: string) => {
    if (!Array.isArray(list)) return;
    for (const raw of list) {
      if (!raw || typeof raw !== "object") continue;
      const obj = raw as Record<string, unknown>;
      const tMs =
        typeof obj.t_ms === "number"
          ? obj.t_ms
          : typeof obj.time_ms === "number"
            ? obj.time_ms
            : typeof obj.delay_ms === "number"
              ? obj.delay_ms
              : null;

      let pos = "--";
      if (Array.isArray(obj.pos) && obj.pos.length >= 2) {
        pos = `(${Math.round(Number(obj.pos[0]))}, ${Math.round(Number(obj.pos[1]))})`;
      } else if (Array.isArray(obj.point) && obj.point.length >= 2) {
        pos = `(${Math.round(Number(obj.point[0]))}, ${Math.round(Number(obj.point[1]))})`;
      } else if (typeof obj.x === "number" && typeof obj.y === "number") {
        pos = `(${Math.round(obj.x)}, ${Math.round(obj.y)})`;
      } else if (typeof obj.target === "string") {
        pos = obj.target;
      }

      results.push({
        t_ms: tMs,
        unit: String(obj.unit ?? obj.troop ?? obj.slot ?? "--"),
        type: String(obj.action ?? obj.type ?? obj.kind ?? "deploy"),
        pos,
        note: String(obj.note ?? obj.reason ?? obj.comment ?? ""),
        stage: stageLabel,
      });
    }
  };

  pushList(detail.actions);
  pushList(detail.timeline);
  pushList(detail.stage_1_actions, "S1");
  pushList(detail.stage_2_actions, "S2");

  const plan = detail.plan as Record<string, unknown> | undefined;
  if (plan && typeof plan === "object") {
    pushList(plan.actions);
  }

  const stages = detail.stages;
  if (Array.isArray(stages)) {
    stages.forEach((st, idx) => {
      if (!st || typeof st !== "object") return;
      const stObj = st as Record<string, unknown>;
      const stLabel = `S${idx + 1}`;
      pushList(stObj.actions, stLabel);
      const stPlan = stObj.plan as Record<string, unknown> | undefined;
      if (stPlan && typeof stPlan === "object") {
        pushList(stPlan.actions, stLabel);
      }
    });
  }

  return results;
}

export function MatchDetailDrawer({ item, onClose }: MatchDetailDrawerProps) {
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<"overview" | "json">("overview");
  const [fullscreen, setFullscreen] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!item) return;
    setTab("overview");
    setDetail(null);
    setError(null);

    if (!item.json_path) return;
    let cancelled = false;
    setLoading(true);
    api
      .getHistoryDetail(item.json_path)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load battle JSON");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [item]);

  useEffect(() => {
    if (!item) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !fullscreen) onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [item, fullscreen, onClose]);

  const actions = useMemo(() => extractTimeline(detail), [detail]);

  const swaps = useMemo(() => {
    const unwrapped = unwrapDetailPayload(detail);
    if (!unwrapped) return [];
    const raw = unwrapped.stage_1_swaps ?? unwrapped.swaps;
    if (Array.isArray(raw)) return raw;
    if (raw && typeof raw === "object") {
      const nested = (raw as Record<string, unknown>).swaps;
      if (Array.isArray(nested)) return nested;
      return [raw];
    }
    return [];
  }, [detail]);

  if (!item) return null;

  const overlayUrl = item.overlay_path ? api.getDebugImageUrl(item.overlay_path) : null;
  const rawJsonString = detail ? JSON.stringify(detail, null, 2) : "";

  const handleCopyJson = async () => {
    if (!rawJsonString) return;
    try {
      await navigator.clipboard.writeText(rawJsonString);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-black/65" role="dialog" aria-modal="true">
      <div className="flex h-full w-full max-w-2xl flex-col border-l border-[#232933] bg-[#111419] shadow-2xl">
        {/* Drawer Header */}
        <div className="flex items-start justify-between gap-3 border-b border-[#232933] px-5 py-4">
          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <ModeBadge mode={item.mode} />
              <span className="rounded-[3px] border border-[#232933] bg-[#0B0D10] px-1.5 py-0.5 font-mono text-[11px] text-[#CBD5E1]">
                {item.session}
              </span>
              <span className="font-mono text-[11px] tabular-nums text-[#64748B]">
                {formatTimestampShort(item.timestamp)}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <StarsRating stars={item.stars} mode={item.mode} size={15} />
              <span className="font-mono text-sm font-semibold tabular-nums text-[#F1F5F9]">
                {formatPct(item.destruction_pct, 1)}
              </span>
              <span className="font-mono text-xs tabular-nums text-[#94A3B8]">
                TTFA {formatSec(item.time_to_first_action_s)} · Total {formatSec(item.total_s)}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-[4px] border border-[#232933] bg-[#171B22] p-1.5 text-[#94A3B8] hover:border-[#313A47] hover:text-[#F1F5F9]"
            aria-label="Close detail drawer"
          >
            <X size={16} />
          </button>
        </div>

        {/* Drawer Sub-tabs */}
        <div className="flex items-center justify-between border-b border-[#232933] px-5 py-2">
          <div className="inline-flex rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
            <button
              type="button"
              onClick={() => setTab("overview")}
              className={`inline-flex items-center gap-1.5 rounded-[3px] px-2.5 py-1 text-xs font-medium transition-colors ${
                tab === "overview"
                  ? "bg-[#171B22] text-[#F1F5F9]"
                  : "text-[#94A3B8] hover:text-[#F1F5F9]"
              }`}
            >
              <ListBullets size={14} />
              Overview & Timeline
            </button>
            <button
              type="button"
              onClick={() => setTab("json")}
              className={`inline-flex items-center gap-1.5 rounded-[3px] px-2.5 py-1 text-xs font-medium transition-colors ${
                tab === "json"
                  ? "bg-[#171B22] text-[#F1F5F9]"
                  : "text-[#94A3B8] hover:text-[#F1F5F9]"
              }`}
            >
              <Code size={14} />
              Raw JSON
            </button>
          </div>

          {tab === "json" && rawJsonString && (
            <button
              type="button"
              onClick={() => void handleCopyJson()}
              className="inline-flex items-center gap-1 rounded-[4px] border border-[#232933] bg-[#171B22] px-2.5 py-1 text-xs text-[#CBD5E1] hover:border-[#313A47] hover:text-[#F1F5F9]"
            >
              {copied ? <Check size={13} className="text-[#22C55E]" /> : <Copy size={13} />}
              {copied ? "Copied" : "Copy JSON"}
            </button>
          )}
        </div>

        {/* Drawer Body */}
        <div className="flex-1 overflow-y-auto p-5">
          {tab === "overview" ? (
            <div className="space-y-5">
              {/* Tactical Overlay Preview */}
              {overlayUrl && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-[#CBD5E1]">Tactical Overlay</span>
                    <button
                      type="button"
                      onClick={() => setFullscreen(true)}
                      className="inline-flex items-center gap-1 text-[11px] font-medium text-[#D9A441] hover:text-[#E5B65B]"
                    >
                      <ArrowsOut size={13} />
                      Inspect Fullscreen
                    </button>
                  </div>
                  <div className="tactical-frame rounded-[4px] border border-[#232933] bg-[#080A0D]">
                    <div className="tactical-frame-inner">
                      <button
                        type="button"
                        onClick={() => setFullscreen(true)}
                        className="block w-full cursor-zoom-in focus:outline-none"
                      >
                        <img
                          src={overlayUrl}
                          alt="Match tactical overlay"
                          className="max-h-[260px] w-full object-contain"
                        />
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Signal Badges Row */}
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <div className="rounded-[4px] border border-[#232933] bg-[#0B0D10] p-2.5">
                  <div className="text-[10px] text-[#64748B]">STATUS</div>
                  <div className="mt-1 font-mono text-xs font-semibold text-[#F1F5F9]">
                    {item.status || "--"}
                  </div>
                </div>
                <div className="rounded-[4px] border border-[#232933] bg-[#0B0D10] p-2.5">
                  <div className="text-[10px] text-[#64748B]">STAGES</div>
                  <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-[#F1F5F9]">
                    {item.stages_played ?? 1}
                  </div>
                </div>
                <div className="rounded-[4px] border border-[#232933] bg-[#0B0D10] p-2.5">
                  <div className="text-[10px] text-[#64748B]">LLM PLAN</div>
                  <div
                    className={`mt-1 font-mono text-xs font-semibold ${
                      item.llm_used ? "text-[#22C55E]" : "text-[#F59E0B]"
                    }`}
                  >
                    {item.llm_used ? "LLM ACTIVE" : "FALLBACK"}
                  </div>
                </div>
                <div className="rounded-[4px] border border-[#232933] bg-[#0B0D10] p-2.5">
                  <div className="text-[10px] text-[#64748B]">AUTO-SWAPS</div>
                  <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-[#38BDF8]">
                    {item.swaps_count}
                  </div>
                </div>
              </div>

              {item.fallback_reason && (
                <div className="rounded-[4px] border border-[#F59E0B]/35 bg-[#F59E0B]/8 px-3 py-2 text-xs text-[#FDE68A]">
                  <span className="font-semibold">Fallback reason: </span>
                  <span className="font-mono">{item.fallback_reason}</span>
                </div>
              )}

              {item.banner_detected && (
                <div className="flex items-center gap-2 rounded-[4px] border border-[#F59E0B]/35 bg-[#F59E0B]/8 px-3 py-2 text-xs text-[#FDE68A]">
                  <ShieldWarning size={15} weight="duotone" className="text-[#F59E0B]" />
                  <span>Notification banner detected and dismissed during this cycle.</span>
                </div>
              )}

              {/* Stage 1 Swaps Detail */}
              {swaps.length > 0 && (
                <div className="space-y-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-[#F1F5F9]">
                    <ArrowsLeftRight size={14} className="text-[#38BDF8]" />
                    Stage 1 Auto-Swaps
                  </div>
                  <div className="space-y-1.5">
                    {swaps.map((sw, idx) => {
                      if (sw && typeof sw === "object" && !Array.isArray(sw)) {
                        const obj = sw as Record<string, unknown>;
                        const slot = obj.slot ?? obj.slot_index;
                        const fromUnit = obj.from ?? obj.from_unit ?? obj.old;
                        const toUnit = obj.to ?? obj.to_unit ?? obj.new ?? obj.target;
                        const reason = obj.reason ?? obj.note;
                        if (fromUnit || toUnit) {
                          return (
                            <div
                              key={idx}
                              className="flex flex-wrap items-center justify-between gap-2 rounded-[4px] border border-[#38BDF8]/25 bg-[#0B0D10] px-3 py-2 text-xs"
                            >
                              <div className="flex items-center gap-2 font-mono text-[11px]">
                                {slot !== undefined && (
                                  <span className="rounded-[2px] bg-[#171B22] px-1.5 py-0.5 tabular-nums text-[#94A3B8]">
                                    SLOT {String(slot)}
                                  </span>
                                )}
                                <span className="text-[#94A3B8]">{String(fromUnit ?? "--")}</span>
                                <span className="text-[#38BDF8]">-&gt;</span>
                                <span className="font-semibold text-[#F1F5F9]">
                                  {String(toUnit ?? "--")}
                                </span>
                              </div>
                              {reason !== undefined && reason !== null && String(reason) && (
                                <span className="text-[11px] text-[#94A3B8]">{String(reason)}</span>
                              )}
                            </div>
                          );
                        }
                      }
                      const text = typeof sw === "string" ? sw : JSON.stringify(sw);
                      return (
                        <div
                          key={idx}
                          className="rounded-[4px] border border-[#38BDF8]/25 bg-[#0B0D10] px-3 py-2 font-mono text-[11px] text-[#CBD5E1]"
                        >
                          {text}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Action Timeline Table */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#F1F5F9]">
                    Battle Action Timeline
                  </span>
                  <span className="font-mono text-[10px] tabular-nums text-[#64748B]">
                    {actions.length} ACTIONS
                  </span>
                </div>

                {loading ? (
                  <div className="space-y-2">
                    {[1, 2, 3, 4].map((n) => (
                      <div
                        key={n}
                        className="h-8 animate-pulse rounded-[4px] bg-[#171B22]"
                      />
                    ))}
                  </div>
                ) : error ? (
                  <div className="rounded-[4px] border border-[#EF4444]/35 bg-[#EF4444]/10 px-3 py-2.5 text-xs text-[#FCA5A5]">
                    {error}
                  </div>
                ) : actions.length === 0 ? (
                  <div className="rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-4 text-center text-xs text-[#64748B]">
                    No granular action timeline entries recorded in this cycle JSON.
                  </div>
                ) : (
                  <div className="overflow-x-auto rounded-[4px] border border-[#232933] bg-[#0B0D10]">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-[#232933] bg-[#171B22]/70 font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                          <th className="px-2.5 py-2">t_ms</th>
                          <th className="px-2.5 py-2">Unit</th>
                          <th className="px-2.5 py-2">Type</th>
                          <th className="px-2.5 py-2">Position</th>
                          <th className="px-2.5 py-2">Note</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#232933]/70 font-mono text-[11px]">
                        {actions.map((act, idx) => (
                          <tr key={idx} className="hover:bg-[#171B22]/50">
                            <td className="px-2.5 py-1.5 whitespace-nowrap tabular-nums text-[#D9A441]">
                              {act.stage ? `${act.stage} ` : ""}
                              {act.t_ms !== null ? `${act.t_ms}ms` : "--"}
                            </td>
                            <td className="px-2.5 py-1.5 whitespace-nowrap text-[#F1F5F9]">
                              {act.unit}
                            </td>
                            <td className="px-2.5 py-1.5 whitespace-nowrap text-[#38BDF8]">
                              {act.type}
                            </td>
                            <td className="px-2.5 py-1.5 whitespace-nowrap tabular-nums text-[#94A3B8]">
                              {act.pos}
                            </td>
                            <td className="px-2.5 py-1.5 font-sans text-[11px] text-[#94A3B8]">
                              {act.note || "--"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="rounded-[4px] border border-[#232933] bg-[#080A0D] p-3.5">
              {loading ? (
                <div className="font-mono text-xs text-[#64748B]">Loading cycle JSON...</div>
              ) : error ? (
                <div className="font-mono text-xs text-[#FCA5A5]">{error}</div>
              ) : (
                <pre className="overflow-x-auto font-mono text-[11px] leading-relaxed text-[#CBD5E1]">
                  {rawJsonString || "{}"}
                </pre>
              )}
            </div>
          )}
        </div>
      </div>

      <FullscreenImageModal
        open={fullscreen}
        src={overlayUrl}
        title={`Overlay — ${item.session} (${formatTimestampShort(item.timestamp)})`}
        subtitle={item.overlay_path ?? undefined}
        onClose={() => setFullscreen(false)}
      />
    </div>
  );
}
