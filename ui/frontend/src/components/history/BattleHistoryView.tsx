import { useCallback, useEffect, useState } from "react";
import {
  ArrowsClockwise,
  ArrowsLeftRight,
  Cpu,
  ShieldWarning,
} from "@phosphor-icons/react";
import { api } from "../../lib/api";
import {
  formatNumber,
  formatPct,
  formatSec,
  formatTimestampShort,
} from "../../lib/format";
import type { HistoryItem, HistoryResponse } from "../../types/api";
import { ModeBadge } from "../ui/ModeBadge";
import { StarsRating } from "../ui/StarsRating";
import { MatchDetailDrawer } from "./MatchDetailDrawer";
import { PerformanceChart } from "./PerformanceChart";

interface BattleHistoryViewProps {
  refreshToken: number;
}

export function BattleHistoryView({ refreshToken }: BattleHistoryViewProps) {
  const [sessionFilter, setSessionFilter] = useState("");
  const [modeFilter, setModeFilter] = useState<"" | "builder" | "home">("");
  const [data, setData] = useState<HistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedItem, setSelectedItem] = useState<HistoryItem | null>(null);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getHistory({
        session: sessionFilter || undefined,
        mode: modeFilter || undefined,
        limit: 100,
      });
      setData(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load battle history");
    } finally {
      setLoading(false);
    }
  }, [sessionFilter, modeFilter]);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory, refreshToken]);

  const kpis = data?.kpis;
  const items = data?.items ?? [];
  const sessions = data?.sessions ?? [];

  return (
    <div className="space-y-4">
      {/* Header + Filter Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-base font-semibold text-[#F1F5F9]">Battle History</h1>
          <p className="text-xs text-[#94A3B8]">
            Recorded battle cycles, destruction telemetry, and action timeline replay
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Session selector */}
          <select
            aria-label="Filter by session"
            value={sessionFilter}
            onChange={(e) => setSessionFilter(e.target.value)}
            className="rounded-[4px] border border-[#232933] bg-[#111419] px-2.5 py-1.5 font-mono text-xs text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none"
          >
            <option value="">All Sessions ({sessions.length})</option>
            {sessions.map((s) => {
              const name = typeof s === "string" ? s : s.name;
              const counts =
                typeof s === "string"
                  ? ""
                  : [
                      s.bb_count ? `${s.bb_count} BB` : "",
                      s.hv_count ? `${s.hv_count} HV` : "",
                    ]
                      .filter(Boolean)
                      .join(" · ");
              return (
                <option key={name} value={name}>
                  {counts ? `${name} (${counts})` : name}
                </option>
              );
            })}
          </select>

          {/* Mode segmented filter */}
          <div className="inline-flex rounded-[4px] border border-[#232933] bg-[#111419] p-0.5">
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

          <button
            type="button"
            onClick={() => void loadHistory()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-[4px] border border-[#232933] bg-[#171B22] px-2.5 py-1.5 text-xs font-medium text-[#CBD5E1] transition-colors hover:border-[#313A47] hover:text-[#F1F5F9] disabled:opacity-45"
          >
            <ArrowsClockwise size={13} className={loading ? "animate-spin text-[#D9A441]" : ""} />
            Refresh
          </button>
        </div>
      </div>

      {/* 6 KPI Strip Cards */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {[
          {
            label: "Total Battles",
            value: kpis ? formatNumber(kpis.total_matches) : "--",
            sub: kpis ? `${kpis.bb_count} BB · ${kpis.hv_count} HV` : "--",
            accent: "text-[#F1F5F9]",
          },
          {
            label: "Win Rate",
            value: kpis ? formatPct(kpis.win_rate, 1) : "--",
            sub: "Victory ratio",
            accent: "text-[#22C55E]",
          },
          {
            label: "Avg Destruction",
            value: kpis ? formatPct(kpis.avg_destruction_pct, 1) : "--",
            sub: "Mean damage",
            accent: "text-[#D9A441]",
          },
          {
            label: "Avg First Action",
            value: kpis ? formatSec(kpis.avg_time_to_first_action_s, 1) : "--",
            sub: "Scout to deploy",
            accent: "text-[#F1F5F9]",
          },
          {
            label: "Auto-Swaps",
            value: kpis ? formatNumber(kpis.auto_swaps_executed) : "--",
            sub: "Executed swaps",
            accent: "text-[#38BDF8]",
          },
          {
            label: "LLM Plan Rate",
            value: kpis ? formatPct(kpis.llm_rate_pct, 1) : "--",
            sub: "vs fallback",
            accent: "text-[#F1F5F9]",
          },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-[6px] border border-[#232933] bg-[#111419] px-3.5 py-3"
          >
            <div className="text-[11px] font-medium text-[#94A3B8]">{card.label}</div>
            <div className={`mt-1.5 font-mono text-xl font-bold tabular-nums ${card.accent}`}>
              {card.value}
            </div>
            <div className="mt-1 font-mono text-[10px] tabular-nums text-[#64748B]">
              {card.sub}
            </div>
          </div>
        ))}
      </div>

      {/* Custom Lightweight SVG Trend Chart */}
      <PerformanceChart items={items} onSelectItem={setSelectedItem} />

      {/* Error State */}
      {error && (
        <div className="rounded-[6px] border border-[#EF4444]/40 bg-[#EF4444]/10 px-4 py-3 text-xs text-[#FCA5A5]">
          {error}
        </div>
      )}

      {/* Match History Table */}
      <section className="overflow-hidden rounded-[6px] border border-[#232933] bg-[#111419]">
        <div className="flex items-center justify-between border-b border-[#232933] px-4 py-2.5">
          <span className="text-xs font-semibold text-[#F1F5F9]">Match Log</span>
          <span className="font-mono text-[11px] tabular-nums text-[#64748B]">
            {items.length} RECORDS · CLICK ROW FOR DETAIL DRAWER
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#232933] bg-[#0B0D10] font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                <th className="px-3.5 py-2.5">Timestamp</th>
                <th className="px-3.5 py-2.5">Session</th>
                <th className="px-3.5 py-2.5">Mode</th>
                <th className="px-3.5 py-2.5">Stars</th>
                <th className="px-3.5 py-2.5 text-right">Destruction</th>
                <th className="px-3.5 py-2.5 text-right">TTFA</th>
                <th className="px-3.5 py-2.5 text-right">Duration</th>
                <th className="px-3.5 py-2.5">Signals</th>
                <th className="px-3.5 py-2.5">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#232933]/75">
              {loading && items.length === 0 ? (
                Array.from({ length: 6 }).map((_, i) => (
                  <tr key={i}>
                    <td colSpan={9} className="px-3.5 py-2.5">
                      <div className="h-5 animate-pulse rounded-[3px] bg-[#171B22]" />
                    </td>
                  </tr>
                ))
              ) : items.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-10 text-center text-xs text-[#64748B]">
                    No recorded battles match the current filter.
                  </td>
                </tr>
              ) : (
                items.map((item) => {
                  const statusUp = (item.status || "").toUpperCase();
                  const statusCls =
                    statusUp.includes("WIN") || statusUp.includes("OK") || statusUp.includes("DONE")
                      ? "border-[#22C55E]/30 bg-[#22C55E]/10 text-[#22C55E]"
                      : statusUp.includes("FAIL") || statusUp.includes("ERR")
                        ? "border-[#EF4444]/35 bg-[#EF4444]/10 text-[#EF4444]"
                        : "border-[#232933] bg-[#171B22] text-[#94A3B8]";

                  return (
                    <tr
                      key={item.id}
                      onClick={() => setSelectedItem(item)}
                      className="cursor-pointer transition-colors hover:bg-[#171B22]"
                    >
                      <td className="px-3.5 py-2.5 whitespace-nowrap font-mono text-[11px] tabular-nums text-[#CBD5E1]">
                        {formatTimestampShort(item.timestamp)}
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap font-mono text-[11px] text-[#94A3B8]">
                        {item.session}
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap">
                        <ModeBadge mode={item.mode} compact />
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap">
                        <StarsRating stars={item.stars} mode={item.mode} size={13} />
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap text-right font-mono text-xs font-semibold tabular-nums text-[#F1F5F9]">
                        {formatPct(item.destruction_pct, 0)}
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap text-right font-mono text-[11px] tabular-nums text-[#94A3B8]">
                        {formatSec(item.time_to_first_action_s)}
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap text-right font-mono text-[11px] tabular-nums text-[#94A3B8]">
                        {formatSec(item.total_s)}
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap">
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`inline-flex items-center gap-0.5 rounded-[3px] border px-1.5 py-0.5 font-mono text-[10px] ${
                              item.llm_used
                                ? "border-[#22C55E]/30 bg-[#22C55E]/10 text-[#22C55E]"
                                : "border-[#F59E0B]/30 bg-[#F59E0B]/10 text-[#F59E0B]"
                            }`}
                            title={item.fallback_reason || (item.llm_used ? "LLM strategy" : "Fallback")}
                          >
                            <Cpu size={11} />
                            {item.llm_used ? "LLM" : "FB"}
                          </span>

                          {item.swaps_executed && (
                            <span className="inline-flex items-center gap-0.5 rounded-[3px] border border-[#38BDF8]/30 bg-[#38BDF8]/10 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-[#38BDF8]">
                              <ArrowsLeftRight size={11} />
                              {item.swaps_count}
                            </span>
                          )}

                          {item.banner_detected && (
                            <span
                              className="inline-flex items-center rounded-[3px] border border-[#F59E0B]/35 bg-[#F59E0B]/10 px-1 py-0.5 text-[#F59E0B]"
                              title="Notification banner detected"
                            >
                              <ShieldWarning size={11} />
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap">
                        <span
                          className={`inline-block rounded-[3px] border px-1.5 py-0.5 font-mono text-[10px] font-medium ${statusCls}`}
                        >
                          {item.status || "RECORDED"}
                        </span>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      <MatchDetailDrawer item={selectedItem} onClose={() => setSelectedItem(null)} />
    </div>
  );
}
