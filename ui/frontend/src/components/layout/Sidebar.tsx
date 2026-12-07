import {
  Brain,
  ChartBar,
  Crosshair,
  ShieldChevron,
  SlidersHorizontal,
} from "@phosphor-icons/react";
import type { WsConnectionState } from "../../hooks/useLiveSocket";
import type { HealthResponse, NavTab } from "../../types/api";

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  health: HealthResponse | null;
  wsState: WsConnectionState;
  running: boolean;
  liveMode: boolean;
}

const NAV_ITEMS: Array<{
  id: NavTab;
  label: string;
  shortLabel: string;
  icon: typeof Crosshair;
}> = [
  { id: "command", label: "Command Center", shortLabel: "Command", icon: Crosshair },
  { id: "history", label: "Battle History", shortLabel: "History", icon: ChartBar },
  { id: "memory", label: "Strategy Memory", shortLabel: "Memory", icon: Brain },
  {
    id: "settings",
    label: "Settings & Diagnostics",
    shortLabel: "Settings",
    icon: SlidersHorizontal,
  },
];

export function Sidebar({
  activeTab,
  onSelectTab,
  health,
  wsState,
  running,
  liveMode,
}: SidebarProps) {
  const wsDotClass =
    wsState === "connected"
      ? "bg-[#22C55E]"
      : wsState === "reconnecting" || wsState === "connecting"
        ? "bg-[#F59E0B]"
        : "bg-[#EF4444]";

  const wsLabel =
    wsState === "connected"
      ? "WS STREAM LIVE"
      : wsState === "connecting"
        ? "WS CONNECTING"
        : wsState === "reconnecting"
          ? "WS RECONNECTING"
          : "WS OFFLINE";

  return (
    <aside className="flex shrink-0 flex-col border-b border-[#232933] bg-[#111419] lg:h-[100dvh] lg:w-[228px] lg:sticky lg:top-0 lg:border-r lg:border-b-0">
      {/* Brand Mark */}
      <div className="flex h-14 items-center gap-3 border-b border-[#232933] px-4">
        <div className="relative flex h-8 w-8 shrink-0 items-center justify-center rounded-[4px] border border-[#D9A441]/40 bg-[#D9A441]/10 text-[#D9A441]">
          <ShieldChevron size={19} weight="duotone" />
        </div>
        <div className="min-w-0 leading-tight">
          <div className="truncate text-[13px] font-bold tracking-[0.1em] text-[#F1F5F9]">
            COC AUTOPILOT
          </div>
          <div className="truncate font-mono text-[10px] font-medium tracking-[0.16em] text-[#D9A441]">
            TACTICAL COMMAND
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav
        aria-label="Primary navigation"
        className="flex flex-row gap-1 overflow-x-auto px-2 py-2 lg:flex-1 lg:flex-col lg:gap-1 lg:px-2.5 lg:py-3"
      >
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              aria-current={active ? "page" : undefined}
              className={`group relative flex shrink-0 items-center gap-2.5 rounded-[4px] px-3 py-2 text-left text-xs font-medium transition-colors whitespace-nowrap ${
                active
                  ? "bg-[#171B22] text-[#F1F5F9] border border-[#313A47]"
                  : "border border-transparent text-[#94A3B8] hover:bg-[#171B22]/60 hover:text-[#E2E8F0]"
              }`}
            >
              {active && (
                <span
                  aria-hidden="true"
                  className="absolute left-0 top-1.5 bottom-1.5 hidden w-[2px] rounded-r bg-[#D9A441] lg:block"
                />
              )}
              <Icon
                size={16}
                weight={active ? "duotone" : "regular"}
                className={
                  active
                    ? "text-[#D9A441]"
                    : "text-[#64748B] transition-colors group-hover:text-[#CBD5E1]"
                }
              />
              <span className="hidden sm:inline lg:inline">{item.label}</span>
              <span className="sm:hidden">{item.shortLabel}</span>

              {item.id === "command" && running && (
                <span
                  className={`ml-auto h-1.5 w-1.5 rounded-full ${
                    liveMode ? "bg-[#EF4444]" : "bg-[#F59E0B]"
                  }`}
                />
              )}
            </button>
          );
        })}
      </nav>

      {/* Footer Telemetry */}
      <div className="hidden border-t border-[#232933] px-3.5 py-3 lg:block">
        <div className="rounded-[4px] border border-[#232933] bg-[#0B0D10] px-2.5 py-2">
          <div className="flex items-center justify-between text-[10px] font-mono">
            <span className="inline-flex items-center gap-1.5 text-[#94A3B8]">
              <span className={`h-1.5 w-1.5 rounded-full ${wsDotClass}`} />
              {wsLabel}
            </span>
          </div>
          <div className="mt-1.5 flex items-center justify-between border-t border-[#232933]/80 pt-1.5 font-mono text-[10px] tabular-nums text-[#64748B]">
            <span>ENGINE</span>
            <span className="text-[#94A3B8]">
              {health?.ok ? `v${health.version}` : "OFFLINE"}
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
}
