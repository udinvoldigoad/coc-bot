export function normalizeMode(mode: string | null | undefined): "builder" | "home" | "unknown" {
  const m = (mode ?? "").toLowerCase();
  if (m.includes("builder") || m === "bb") return "builder";
  if (m.includes("home") || m === "hv") return "home";
  return "unknown";
}

export function formatModeLabel(mode: string | null | undefined): string {
  const norm = normalizeMode(mode);
  if (norm === "builder") return "Builder Base";
  if (norm === "home") return "Home Village";
  return mode ? mode.toUpperCase() : "UNKNOWN";
}

export function formatModeShort(mode: string | null | undefined): string {
  const norm = normalizeMode(mode);
  if (norm === "builder") return "BB";
  if (norm === "home") return "HV";
  return "--";
}

export function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return `${value.toFixed(digits)}%`;
}

export function formatSec(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return `${value.toFixed(digits)}s`;
}

export function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return new Intl.NumberFormat("en-US").format(value);
}

export function formatTimestampShort(ts: string | null | undefined): string {
  if (!ts) return "--:--:--";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) {
    // Handle compact YYYYMMDD_HHMMSS or HH:MM:SS formats
    const match = ts.match(/(\d{2}):(\d{2}):(\d{2})/);
    if (match) return match[0];
    const compact = ts.match(/(\d{4})(\d{2})(\d{2})[_T-](\d{2})(\d{2})(\d{2})/);
    if (compact) {
      return `${compact[2]}-${compact[3]} ${compact[4]}:${compact[5]}`;
    }
    return ts.slice(0, 19);
  }
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const mi = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  return `${mm}-${dd} ${hh}:${mi}:${ss}`;
}

export function formatElapsed(startedAt: string | null | undefined, nowMs: number): string {
  if (!startedAt) return "00:00";
  const startMs = Date.parse(startedAt);
  if (Number.isNaN(startMs)) return "00:00";
  const sec = Math.max(0, Math.floor((nowMs - startMs) / 1000));
  const hrs = Math.floor(sec / 3600);
  const mins = Math.floor((sec % 3600) / 60);
  const rem = sec % 60;
  if (hrs > 0) {
    return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

export function normalizeLogLevel(level: string | null | undefined): "INFO" | "WARN" | "ERROR" | "DEBUG" {
  const up = (level ?? "INFO").toUpperCase();
  if (up.includes("ERR") || up.includes("CRIT") || up.includes("FATAL")) return "ERROR";
  if (up.includes("WARN")) return "WARN";
  if (up.includes("DEBUG")) return "DEBUG";
  return "INFO";
}

export const PIPELINE_STEPS = [
  { id: "HOME", label: "HOME" },
  { id: "MATCHING", label: "MATCHING" },
  { id: "SCOUTING", label: "SCOUTING" },
  { id: "AUTO-SWAP", label: "AUTO-SWAP" },
  { id: "PLAN", label: "PLAN" },
  { id: "ATTACK", label: "ATTACK" },
  { id: "RESULT", label: "RESULT" },
] as const;

export function mapStateToStepIndex(state: string | null | undefined, running: boolean): number {
  const s = (state ?? "").trim().toUpperCase();
  if (!s || s === "IDLE" || s === "STOPPED") return running ? 0 : -1;
  if (s.includes("RESULT") || s.includes("DONE") || s.includes("FINISH") || s.includes("COMPLETE")) return 6;
  if (s.includes("ATTACK") || s.includes("DEPLOY") || s.includes("EXEC") || s.includes("BATTLE")) return 5;
  if (s.includes("PLAN") || s.includes("LLM") || s.includes("STRAT")) return 4;
  if (s.includes("SWAP")) return 3;
  if (s.includes("SCOUT") || s.includes("ANALY") || s.includes("VISION") || s.includes("OBSERVE")) return 2;
  if (s.includes("MATCH") || s.includes("SEARCH") || s.includes("FIND") || s.includes("CLOUD")) return 1;
  if (s.includes("HOME") || s.includes("NAV") || s.includes("START") || s.includes("INIT")) return 0;
  return running ? 0 : -1;
}
