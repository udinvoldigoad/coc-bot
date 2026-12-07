import { useCallback, useEffect, useState } from "react";
import {
  ArrowsClockwise,
  Brain,
  Trash,
} from "@phosphor-icons/react";
import { api } from "../../lib/api";
import { formatNumber, formatPct } from "../../lib/format";
import type { MemoryEpisode, MemoryResponse } from "../../types/api";
import { ConfirmTextModal } from "../ui/ConfirmTextModal";
import { ModeBadge } from "../ui/ModeBadge";
import { StarsRating } from "../ui/StarsRating";

interface StrategyMemoryViewProps {
  refreshToken: number;
  onNotify: (tone: "success" | "warning" | "error" | "info", title: string, detail?: string) => void;
}

function formatArmyList(ep: MemoryEpisode): string[] {
  if (typeof ep.army_signature === "string" && ep.army_signature.trim()) {
    return ep.army_signature
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }
  if (Array.isArray(ep.army_units) && ep.army_units.length > 0) {
    return ep.army_units.map(String);
  }
  if (Array.isArray(ep.units) && ep.units.length > 0) {
    return ep.units.map(String);
  }
  if (Array.isArray(ep.army)) {
    return ep.army.map(String);
  }
  if (ep.army && typeof ep.army === "object") {
    return Object.entries(ep.army).map(([k, v]) => `${k} x${v}`);
  }
  if (typeof ep.army === "string" && ep.army.trim()) {
    return ep.army.split(",").map((s) => s.trim()).filter(Boolean);
  }
  return [];
}

function verdictBadgeClass(verdict: string | undefined): string {
  const v = (verdict ?? "").toUpperCase();
  if (v === "PROVEN") {
    return "border-[#22C55E]/35 bg-[#22C55E]/12 text-[#22C55E]";
  }
  if (v === "AVOID") {
    return "border-[#EF4444]/40 bg-[#EF4444]/12 text-[#EF4444]";
  }
  return "border-[#F59E0B]/35 bg-[#F59E0B]/12 text-[#F59E0B]";
}

export function StrategyMemoryView({ refreshToken, onNotify }: StrategyMemoryViewProps) {
  const [modeFilter, setModeFilter] = useState<"" | "builder" | "home">("");
  const [verdictFilter, setVerdictFilter] = useState<"" | "PROVEN" | "MIXED" | "AVOID">("");
  const [data, setData] = useState<MemoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [recalibrating, setRecalibrating] = useState(false);
  const [resetModalOpen, setResetModalOpen] = useState(false);
  const [resetting, setResetting] = useState(false);

  const loadMemory = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getMemory({
        mode: modeFilter || undefined,
        verdict: verdictFilter || undefined,
      });
      setData(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load strategy memory");
    } finally {
      setLoading(false);
    }
  }, [modeFilter, verdictFilter]);

  useEffect(() => {
    void loadMemory();
  }, [loadMemory, refreshToken]);

  const handleRecalibrate = async () => {
    setRecalibrating(true);
    try {
      const res = await api.recalibrateMemory();
      onNotify(
        "success",
        "Memory Recalibrated",
        `Updated ${res.changed} of ${res.total} stored episodes.`,
      );
      await loadMemory();
    } catch (err) {
      onNotify(
        "error",
        "Recalibration Failed",
        err instanceof Error ? err.message : "Unable to recalibrate memory",
      );
    } finally {
      setRecalibrating(false);
    }
  };

  const handleResetConfirm = async () => {
    setResetting(true);
    try {
      await api.resetMemory("RESET");
      setResetModalOpen(false);
      onNotify("warning", "Strategy Memory Reset", "All recorded strategy episodes were cleared.");
      await loadMemory();
    } catch (err) {
      onNotify(
        "error",
        "Reset Failed",
        err instanceof Error ? err.message : "Unable to reset memory",
      );
    } finally {
      setResetting(false);
    }
  };

  const episodes = data?.episodes ?? [];

  return (
    <div className="space-y-4">
      {/* Header + Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-base font-semibold text-[#F1F5F9]">Strategy Memory</h1>
          <p className="text-xs text-[#94A3B8]">
            Episodic attack verdicts, winning entry vectors, and learned battle lessons
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={recalibrating || loading}
            onClick={() => void handleRecalibrate()}
            className="inline-flex items-center gap-1.5 rounded-[4px] border border-[#D9A441]/40 bg-[#D9A441]/12 px-3 py-1.5 text-xs font-semibold text-[#D9A441] transition-colors hover:bg-[#D9A441]/20 disabled:opacity-45"
          >
            <ArrowsClockwise size={14} className={recalibrating ? "animate-spin" : ""} />
            {recalibrating ? "Recalibrating..." : "Recalibrate"}
          </button>

          <button
            type="button"
            disabled={resetting}
            onClick={() => setResetModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-[4px] border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-1.5 text-xs font-semibold text-[#FCA5A5] transition-colors hover:bg-[#EF4444]/20 disabled:opacity-45"
          >
            <Trash size={14} />
            Reset Memory
          </button>
        </div>
      </div>

      {/* Aggregate KPI Cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-[6px] border border-[#232933] bg-[#111419] px-4 py-3">
          <div className="text-[11px] font-medium text-[#94A3B8]">Total Episodes</div>
          <div className="mt-1.5 font-mono text-xl font-bold tabular-nums text-[#F1F5F9]">
            {data ? formatNumber(data.total) : "--"}
          </div>
          <div className="mt-1 font-mono text-[10px] text-[#64748B]">Stored memory records</div>
        </div>

        <div className="rounded-[6px] border border-[#232933] bg-[#111419] px-4 py-3">
          <div className="text-[11px] font-medium text-[#94A3B8]">Memory Win Rate</div>
          <div className="mt-1.5 font-mono text-xl font-bold tabular-nums text-[#22C55E]">
            {data ? formatPct(data.win_rate, 1) : "--"}
          </div>
          <div className="mt-1 font-mono text-[10px] text-[#64748B]">Across filtered episodes</div>
        </div>

        <div className="rounded-[6px] border border-[#232933] bg-[#111419] px-4 py-3">
          <div className="text-[11px] font-medium text-[#94A3B8]">Average Score</div>
          <div className="mt-1.5 font-mono text-xl font-bold tabular-nums text-[#D9A441]">
            {data && typeof data.avg_score === "number" ? data.avg_score.toFixed(2) : "--"}
          </div>
          <div className="mt-1 font-mono text-[10px] text-[#64748B]">Composite rating</div>
        </div>

        <div className="rounded-[6px] border border-[#232933] bg-[#111419] px-4 py-3">
          <div className="text-[11px] font-medium text-[#94A3B8]">Top Vector</div>
          <div className="mt-1.5 truncate font-mono text-sm font-semibold text-[#F1F5F9]">
            {data?.best_style || "--"}
          </div>
          <div className="mt-1 truncate font-mono text-[11px] text-[#38BDF8]">
            Side: {data?.best_side || "--"}
          </div>
        </div>
      </div>

      {/* Summary Report Panel */}
      {data?.summary_text && (
        <section className="rounded-[6px] border border-[#232933] bg-[#111419]">
          <div className="flex items-center gap-2 border-b border-[#232933] px-4 py-2.5">
            <Brain size={15} weight="duotone" className="text-[#D9A441]" />
            <span className="text-xs font-semibold text-[#F1F5F9]">Synthesized Memory Report</span>
          </div>
          <pre className="max-h-44 overflow-y-auto bg-[#080A0D] px-4 py-3 font-mono text-[11.5px] leading-relaxed whitespace-pre-wrap text-[#CBD5E1]">
            {data.summary_text}
          </pre>
        </section>
      )}

      {/* Filters Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-[6px] border border-[#232933] bg-[#111419] px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#64748B]">
              Mode
            </span>
            <div className="inline-flex rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
              {(
                [
                  { value: "", label: "All" },
                  { value: "builder", label: "Builder" },
                  { value: "home", label: "Home" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setModeFilter(opt.value)}
                  className={`rounded-[3px] px-2.5 py-1 text-xs font-medium transition-colors ${
                    modeFilter === opt.value
                      ? "bg-[#171B22] text-[#F1F5F9]"
                      : "text-[#94A3B8] hover:text-[#F1F5F9]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#64748B]">
              Verdict
            </span>
            <div className="inline-flex rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
              {(
                [
                  { value: "", label: "All" },
                  { value: "PROVEN", label: "PROVEN" },
                  { value: "MIXED", label: "MIXED" },
                  { value: "AVOID", label: "AVOID" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setVerdictFilter(opt.value)}
                  className={`rounded-[3px] px-2.5 py-1 font-mono text-[11px] font-medium transition-colors ${
                    verdictFilter === opt.value
                      ? opt.value === "PROVEN"
                        ? "bg-[#22C55E]/15 text-[#22C55E]"
                        : opt.value === "MIXED"
                          ? "bg-[#F59E0B]/15 text-[#F59E0B]"
                          : opt.value === "AVOID"
                            ? "bg-[#EF4444]/15 text-[#EF4444]"
                            : "bg-[#171B22] text-[#F1F5F9]"
                      : "text-[#94A3B8] hover:text-[#F1F5F9]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <span className="font-mono text-[11px] tabular-nums text-[#64748B]">
          {episodes.length} EPISODES
        </span>
      </div>

      {error && (
        <div className="rounded-[6px] border border-[#EF4444]/40 bg-[#EF4444]/10 px-4 py-3 text-xs text-[#FCA5A5]">
          {error}
        </div>
      )}

      {/* Episodes Table */}
      <section className="overflow-hidden rounded-[6px] border border-[#232933] bg-[#111419]">
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#232933] bg-[#0B0D10] font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                <th className="px-3.5 py-2.5">Verdict</th>
                <th className="px-3.5 py-2.5">Mode</th>
                <th className="px-3.5 py-2.5 text-right">Score</th>
                <th className="px-3.5 py-2.5">Result</th>
                <th className="px-3.5 py-2.5">Army & Entry</th>
                <th className="px-3.5 py-2.5">Lesson</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#232933]/75">
              {loading && episodes.length === 0 ? (
                Array.from({ length: 5 }).map((_, i) => (
                  <tr key={i}>
                    <td colSpan={6} className="px-3.5 py-3">
                      <div className="h-6 animate-pulse rounded-[3px] bg-[#171B22]" />
                    </td>
                  </tr>
                ))
              ) : episodes.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-10 text-center text-xs text-[#64748B]">
                    No strategy memory episodes recorded for the selected filters.
                  </td>
                </tr>
              ) : (
                episodes.map((ep, idx) => {
                  const armyTags = formatArmyList(ep);
                  const style = ep.spread_style || ep.style || "";
                  const side =
                    (Array.isArray(ep.entry_sides) && ep.entry_sides.length > 0
                      ? ep.entry_sides.join("+")
                      : "") ||
                    ep.entry_side ||
                    ep.side ||
                    "--";
                  const verdict = String(ep.verdict || "MIXED").toUpperCase();
                  return (
                    <tr key={ep.id || idx} className="align-top hover:bg-[#171B22]/60">
                      <td className="px-3.5 py-3 whitespace-nowrap">
                        <span
                          className={`inline-block rounded-[3px] border px-2 py-0.5 font-mono text-[10px] font-semibold tracking-wide ${verdictBadgeClass(
                            verdict,
                          )}`}
                        >
                          {verdict}
                        </span>
                      </td>
                      <td className="px-3.5 py-3 whitespace-nowrap">
                        <ModeBadge mode={ep.mode} compact />
                      </td>
                      <td className="px-3.5 py-3 whitespace-nowrap text-right font-mono text-xs font-semibold tabular-nums text-[#F1F5F9]">
                        {typeof ep.score === "number" ? ep.score.toFixed(2) : "--"}
                      </td>
                      <td className="px-3.5 py-3 whitespace-nowrap">
                        <div className="flex flex-col gap-1">
                          <StarsRating stars={ep.stars} mode={ep.mode} size={12} />
                          <span className="font-mono text-[11px] tabular-nums text-[#94A3B8]">
                            {formatPct(ep.destruction_pct, 0)}
                          </span>
                        </div>
                      </td>
                      <td className="px-3.5 py-3">
                        <div className="space-y-1.5">
                          <div className="flex flex-wrap items-center gap-1 font-mono text-[10px] text-[#94A3B8]">
                            {style && (
                              <span className="rounded-[2px] border border-[#313A47] bg-[#0B0D10] px-1.5 py-0.5 text-[#E2E8F0]">
                                {style}
                              </span>
                            )}
                            <span className="rounded-[2px] border border-[#232933] bg-[#0B0D10] px-1.5 py-0.5 text-[#38BDF8]">
                              {side}
                            </span>
                          </div>
                          {armyTags.length > 0 && (
                            <div className="flex flex-wrap gap-1">
                              {armyTags.slice(0, 6).map((tag, ti) => (
                                <span
                                  key={ti}
                                  className="rounded-[2px] bg-[#171B22] px-1.5 py-0.5 font-mono text-[10px] text-[#94A3B8]"
                                >
                                  {tag}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      </td>
                      <td className="max-w-md px-3.5 py-3 text-xs leading-relaxed text-[#CBD5E1]">
                        {ep.lesson || ep.notes || "--"}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      <ConfirmTextModal
        open={resetModalOpen}
        title="Reset Strategy Memory"
        description="This permanently clears all stored battle episodes and learned tactical lessons from the active memory file. This operation cannot be undone."
        requiredText="RESET"
        confirmLabel="Clear Strategy Memory"
        busy={resetting}
        summaryRows={[
          { label: "Episodes to Delete", value: String(data?.total ?? 0) },
          { label: "Current Win Rate", value: data ? formatPct(data.win_rate, 1) : "--" },
        ]}
        onCancel={() => setResetModalOpen(false)}
        onConfirm={() => void handleResetConfirm()}
      />
    </div>
  );
}
