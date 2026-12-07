import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Copy,
  MagnifyingGlass,
  TerminalWindow,
  Trash,
} from "@phosphor-icons/react";
import type { WsConnectionState } from "../../hooks/useLiveSocket";
import { formatTimestampShort, normalizeLogLevel } from "../../lib/format";
import type { LogEntry } from "../../types/api";

interface TelemetryTerminalProps {
  logs: LogEntry[];
  wsState: WsConnectionState;
  onClear: () => void;
}

type LevelFilter = "ALL" | "INFO" | "WARN" | "ERROR";

export function TelemetryTerminal({ logs, wsState, onClear }: TelemetryTerminalProps) {
  const [levelFilter, setLevelFilter] = useState<LevelFilter>("ALL");
  const [query, setQuery] = useState("");
  const [autoScroll, setAutoScroll] = useState(true);
  const [copied, setCopied] = useState(false);

  const containerRef = useRef<HTMLDivElement | null>(null);

  const filteredLogs = useMemo(() => {
    const q = query.trim().toLowerCase();
    return logs.filter((entry) => {
      const norm = normalizeLogLevel(entry.level);
      if (levelFilter !== "ALL" && norm !== levelFilter) return false;
      if (q && !entry.message.toLowerCase().includes(q) && !entry.ts.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [logs, levelFilter, query]);

  useEffect(() => {
    if (!autoScroll || !containerRef.current) return;
    containerRef.current.scrollTop = containerRef.current.scrollHeight;
  }, [filteredLogs, autoScroll]);

  const handleCopy = async () => {
    const text = filteredLogs
      .map((l) => `[${formatTimestampShort(l.ts)}] [${normalizeLogLevel(l.level)}] ${l.message}`)
      .join("\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable in restricted context
    }
  };

  return (
    <section className="flex flex-col rounded-[6px] border border-[#232933] bg-[#111419]">
      {/* Terminal Header Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232933] px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <TerminalWindow size={15} weight="duotone" className="text-[#D9A441]" />
          <span className="text-xs font-semibold text-[#F1F5F9]">Live Telemetry Log</span>
          <span className="rounded-[3px] border border-[#232933] bg-[#0B0D10] px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-[#94A3B8]">
            {filteredLogs.length}/{logs.length}
          </span>
          <span
            className={`hidden items-center gap-1 font-mono text-[10px] sm:inline-flex ${
              wsState === "connected" ? "text-[#22C55E]" : "text-[#F59E0B]"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                wsState === "connected" ? "bg-[#22C55E]" : "bg-[#F59E0B]"
              }`}
            />
            {wsState === "connected" ? "STREAMING" : "POLLING"}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Level filters */}
          <div className="flex items-center rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
            {(["ALL", "INFO", "WARN", "ERROR"] as const).map((lvl) => {
              const active = levelFilter === lvl;
              return (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setLevelFilter(lvl)}
                  className={`rounded-[3px] px-2 py-0.5 font-mono text-[10px] font-medium transition-colors ${
                    active
                      ? lvl === "ERROR"
                        ? "bg-[#EF4444]/15 text-[#EF4444]"
                        : lvl === "WARN"
                          ? "bg-[#F59E0B]/15 text-[#F59E0B]"
                          : "bg-[#171B22] text-[#F1F5F9]"
                      : "text-[#64748B] hover:text-[#CBD5E1]"
                  }`}
                >
                  {lvl}
                </button>
              );
            })}
          </div>

          {/* Search */}
          <div className="relative">
            <MagnifyingGlass
              size={13}
              className="pointer-events-none absolute top-1/2 left-2 -translate-y-1/2 text-[#64748B]"
            />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter logs..."
              aria-label="Filter telemetry logs"
              className="w-36 rounded-[4px] border border-[#232933] bg-[#0B0D10] py-1 pr-2 pl-7 font-mono text-[11px] text-[#F1F5F9] placeholder:text-[#64748B] focus:border-[#D9A441]/60 focus:outline-none sm:w-44"
            />
          </div>

          {/* Auto-scroll */}
          <button
            type="button"
            onClick={() => setAutoScroll((v) => !v)}
            className={`rounded-[4px] border px-2 py-1 font-mono text-[10px] font-medium transition-colors ${
              autoScroll
                ? "border-[#D9A441]/40 bg-[#D9A441]/10 text-[#D9A441]"
                : "border-[#232933] bg-[#171B22] text-[#94A3B8] hover:text-[#F1F5F9]"
            }`}
          >
            AUTO-SCROLL {autoScroll ? "ON" : "OFF"}
          </button>

          {/* Copy */}
          <button
            type="button"
            onClick={() => void handleCopy()}
            disabled={filteredLogs.length === 0}
            className="inline-flex items-center gap-1 rounded-[4px] border border-[#232933] bg-[#171B22] px-2 py-1 text-[11px] text-[#CBD5E1] transition-colors hover:border-[#313A47] hover:text-[#F1F5F9] disabled:opacity-40"
            title="Copy filtered logs"
          >
            {copied ? <Check size={12} className="text-[#22C55E]" /> : <Copy size={12} />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>

          {/* Clear */}
          <button
            type="button"
            onClick={onClear}
            disabled={logs.length === 0}
            className="inline-flex items-center gap-1 rounded-[4px] border border-[#232933] bg-[#171B22] px-2 py-1 text-[11px] text-[#CBD5E1] transition-colors hover:border-[#313A47] hover:text-[#F1F5F9] disabled:opacity-40"
            title="Clear terminal buffer"
          >
            <Trash size={12} />
            <span>Clear</span>
          </button>
        </div>
      </div>

      {/* Log Output Area */}
      <div
        ref={containerRef}
        className="h-[248px] overflow-y-auto bg-[#080A0D] px-3.5 py-2.5 font-mono text-[11.5px] leading-[1.55]"
      >
        {filteredLogs.length === 0 ? (
          <div className="flex h-full items-center justify-center text-xs text-[#64748B]">
            {logs.length === 0
              ? "Awaiting bot telemetry stream..."
              : "No log lines match the current filter."}
          </div>
        ) : (
          <div className="space-y-0.5">
            {filteredLogs.map((entry, idx) => {
              const lvl = normalizeLogLevel(entry.level);
              const badgeCls =
                lvl === "ERROR"
                  ? "bg-[#EF4444]/15 text-[#EF4444]"
                  : lvl === "WARN"
                    ? "bg-[#F59E0B]/15 text-[#F59E0B]"
                    : lvl === "DEBUG"
                      ? "bg-[#313A47]/40 text-[#94A3B8]"
                      : "bg-[#38BDF8]/10 text-[#38BDF8]";

              const msgCls =
                lvl === "ERROR"
                  ? "text-[#FCA5A5]"
                  : lvl === "WARN"
                    ? "text-[#FDE68A]"
                    : "text-[#CBD5E1]";

              return (
                <div
                  key={`${entry.ts}-${idx}`}
                  className="flex items-start gap-2 rounded-[2px] px-1 py-0.5 hover:bg-[#111419]"
                >
                  <span className="shrink-0 tabular-nums text-[#64748B]">
                    {formatTimestampShort(entry.ts)}
                  </span>
                  <span
                    className={`mt-0.5 inline-block w-11 shrink-0 rounded-[2px] text-center text-[10px] font-semibold ${badgeCls}`}
                  >
                    {lvl}
                  </span>
                  <span className={`min-w-0 flex-1 break-words whitespace-pre-wrap ${msgCls}`}>
                    {entry.message}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
