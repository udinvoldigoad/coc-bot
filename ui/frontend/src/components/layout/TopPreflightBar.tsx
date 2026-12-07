import { useEffect, useState } from "react";
import {
  ArrowsClockwise,
  Cpu,
  DeviceMobile,
  StopCircle,
  WarningOctagon,
} from "@phosphor-icons/react";
import { formatElapsed } from "../../lib/format";
import type { NavTab, PreflightResponse, RunStatus } from "../../types/api";

interface TopPreflightBarProps {
  preflight: PreflightResponse | null;
  preflightLoading: boolean;
  onRefreshPreflight: () => void;
  status: RunStatus;
  stopping: boolean;
  onEmergencyStop: () => void;
  onOpenSettings: (tab: NavTab) => void;
}

export function TopPreflightBar({
  preflight,
  preflightLoading,
  onRefreshPreflight,
  status,
  stopping,
  onEmergencyStop,
  onOpenSettings,
}: TopPreflightBarProps) {
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  useEffect(() => {
    if (!status.running) return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [status.running, status.started_at]);

  // ADB status semantics
  const adb = preflight?.adb;
  const adbReady = adb?.status === "ready";
  const adbPortrait = adb?.status === "portrait";
  const adbTone = adbReady
    ? {
        dot: "bg-[#22C55E]",
        border: "border-[#22C55E]/30 bg-[#22C55E]/5",
        text: "text-[#22C55E]",
        label: "ADB READY",
      }
    : adbPortrait
      ? {
          dot: "bg-[#F59E0B]",
          border: "border-[#F59E0B]/35 bg-[#F59E0B]/10",
          text: "text-[#F59E0B]",
          label: "PORTRAIT",
        }
      : {
          dot: "bg-[#EF4444]",
          border: "border-[#EF4444]/35 bg-[#EF4444]/10",
          text: "text-[#EF4444]",
          label: adb?.status === "adb_missing" ? "ADB MISSING" : "ADB OFFLINE",
        };

  const adbMeta =
    adb?.width && adb?.height
      ? `${adb.width}x${adb.height}${adb.orientation ? ` ${adb.orientation.toUpperCase()}` : ""}`
      : adb?.serial
        ? adb.serial
        : adb?.error
          ? adb.error
          : "No device detected";

  // 9Router / LLM status semantics
  const llm = preflight?.llm;
  const llmOnline = Boolean(llm?.online);

  // Bot runtime badge semantics
  const botBadge = !status.running
    ? {
        label: "IDLE",
        classes: "border-[#232933] bg-[#171B22] text-[#94A3B8]",
        dot: "bg-[#64748B]",
      }
    : status.live
      ? {
          label: "LIVE",
          classes: "border-[#EF4444]/50 bg-[#EF4444]/15 text-[#FCA5A5]",
          dot: "bg-[#EF4444]",
        }
      : {
          label: "DRY-RUN",
          classes: "border-[#F59E0B]/45 bg-[#F59E0B]/12 text-[#F59E0B]",
          dot: "bg-[#F59E0B]",
        };

  return (
    <header className="sticky top-0 z-30 flex min-h-14 flex-wrap items-center justify-between gap-2.5 border-b border-[#232933] bg-[#111419]/95 px-4 py-2 backdrop-blur-sm">
      {/* Left Pre-Flight Telemetry Pills */}
      <div className="flex flex-wrap items-center gap-2">
        {/* ADB Pill */}
        <div
          className={`flex items-center gap-2 rounded-[4px] border px-2.5 py-1.5 text-xs ${adbTone.border}`}
          title={adb?.error || adb?.serial || "ADB Device Status"}
        >
          <DeviceMobile size={15} weight="regular" className={adbTone.text} />
          <span className={`h-1.5 w-1.5 rounded-full ${adbTone.dot}`} />
          <span className={`font-mono text-[11px] font-semibold tracking-wide ${adbTone.text}`}>
            {adbTone.label}
          </span>
          <span className="hidden max-w-[180px] truncate border-l border-[#232933] pl-2 font-mono text-[11px] tabular-nums text-[#94A3B8] sm:inline">
            {adbMeta}
          </span>
          <button
            type="button"
            onClick={onRefreshPreflight}
            disabled={preflightLoading}
            className="ml-0.5 rounded-[3px] p-0.5 text-[#94A3B8] transition-colors hover:bg-[#1D222B] hover:text-[#F1F5F9] disabled:opacity-40"
            title="Refresh ADB and LLM preflight"
            aria-label="Refresh preflight checks"
          >
            <ArrowsClockwise
              size={13}
              className={preflightLoading ? "animate-spin text-[#D9A441]" : ""}
            />
          </button>
        </div>

        {/* 9Router / LLM Pill — Loud Crimson Alert when Offline */}
        {llmOnline ? (
          <button
            type="button"
            onClick={() => onOpenSettings("settings")}
            className="flex items-center gap-2 rounded-[4px] border border-[#22C55E]/30 bg-[#22C55E]/5 px-2.5 py-1.5 text-xs transition-colors hover:border-[#22C55E]/50"
            title={`${llm?.base_url ?? ""} · ${llm?.models_count ?? 0} models`}
          >
            <Cpu size={15} weight="regular" className="text-[#22C55E]" />
            <span className="h-1.5 w-1.5 rounded-full bg-[#22C55E]" />
            <span className="font-mono text-[11px] font-semibold tracking-wide text-[#22C55E]">
              9ROUTER ONLINE
            </span>
            <span className="hidden max-w-[150px] truncate border-l border-[#232933] pl-2 font-mono text-[11px] text-[#CBD5E1] md:inline">
              {llm?.model || "default"}
            </span>
            {llm?.latency_ms !== null && llm?.latency_ms !== undefined && (
              <span className="font-mono text-[11px] tabular-nums text-[#94A3B8]">
                {Math.round(llm.latency_ms)}ms
              </span>
            )}
          </button>
        ) : (
          <button
            type="button"
            onClick={() => onOpenSettings("settings")}
            className="flex items-center gap-2 rounded-[4px] border border-[#EF4444]/65 bg-[#EF4444]/15 px-2.5 py-1.5 text-xs text-[#FECACA] transition-colors hover:bg-[#EF4444]/22"
            title={llm?.error || "9Router / LLM endpoint is unreachable"}
          >
            <WarningOctagon size={15} weight="duotone" className="shrink-0 text-[#EF4444]" />
            <span className="font-mono text-[11px] font-semibold tracking-wide text-[#FCA5A5]">
              9ROUTER OFFLINE
            </span>
            <span className="hidden border-l border-[#EF4444]/35 pl-2 text-[11px] text-[#FECACA] sm:inline">
              Start 9Router before running
            </span>
          </button>
        )}
      </div>

      {/* Right Runtime Status + Emergency Stop */}
      <div className="flex items-center gap-2.5">
        <div
          className={`flex items-center gap-2 rounded-[4px] border px-2.5 py-1.5 font-mono text-[11px] font-semibold tracking-wider ${botBadge.classes}`}
        >
          <span className={`h-1.5 w-1.5 rounded-full ${botBadge.dot}`} />
          <span>{botBadge.label}</span>
          {status.running && (
            <>
              <span className="border-l border-current/25 pl-2 tabular-nums">
                {formatElapsed(status.started_at, nowMs)}
              </span>
              {status.pid && (
                <span className="hidden text-[10px] opacity-75 tabular-nums sm:inline">
                  PID {status.pid}
                </span>
              )}
            </>
          )}
        </div>

        <button
          type="button"
          onClick={onEmergencyStop}
          disabled={!status.running || stopping}
          className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-[4px] px-3 py-1.5 text-xs font-semibold transition-colors active:scale-[0.98] ${
            status.running
              ? "border border-[#EF4444] bg-[#EF4444] text-white hover:bg-[#DC2626]"
              : "cursor-not-allowed border border-[#232933] bg-[#171B22] text-[#64748B]"
          }`}
        >
          <StopCircle size={15} weight={status.running ? "fill" : "regular"} />
          {stopping ? "Stopping..." : "Emergency Stop"}
        </button>
      </div>
    </header>
  );
}
