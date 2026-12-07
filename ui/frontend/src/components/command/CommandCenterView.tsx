import { useEffect, useState } from "react";
import {
  CastleTurret,
  CheckCircle,
  Hammer,
  Play,
  ShieldWarning,
  Warning,
  XCircle,
} from "@phosphor-icons/react";
import type { WsConnectionState } from "../../hooks/useLiveSocket";
import type {
  BotMode,
  ConfigResponse,
  LogEntry,
  PreflightResponse,
  RunStartRequest,
  RunStatus,
} from "../../types/api";
import { ConfirmTextModal } from "../ui/ConfirmTextModal";
import { SwitchToggle } from "../ui/SwitchToggle";
import { StateStepper } from "./StateStepper";
import { TacticalViewport } from "./TacticalViewport";
import { TelemetryTerminal } from "./TelemetryTerminal";

interface CommandCenterViewProps {
  status: RunStatus;
  logs: LogEntry[];
  wsState: WsConnectionState;
  overlayVersion: number;
  preflight: PreflightResponse | null;
  config: ConfigResponse | null;
  latestHistoryOverlay: { path: string; label: string } | null;
  starting: boolean;
  onStartRun: (payload: RunStartRequest) => Promise<void>;
  onClearLogs: () => void;
}

export function CommandCenterView({
  status,
  logs,
  wsState,
  overlayVersion,
  preflight,
  config,
  latestHistoryOverlay,
  starting,
  onStartRun,
  onClearLogs,
}: CommandCenterViewProps) {
  const [mode, setMode] = useState<BotMode>("builder");
  const [live, setLive] = useState(false);
  const [loop, setLoop] = useState(true);
  const [autoNav, setAutoNav] = useState(true);
  const [useMemory, setUseMemory] = useState(true);

  // Builder Base contextual options
  const [bbMaxStage, setBbMaxStage] = useState<1 | 2>(2);
  const [bbFastDeploy, setBbFastDeploy] = useState(false);

  // Home Village contextual options
  const [minGold, setMinGold] = useState<number>(300000);
  const [minElixir, setMinElixir] = useState<number>(300000);
  const [minDe, setMinDe] = useState<number>(0);
  const [maxSkips, setMaxSkips] = useState<number>(15);

  // Output session name (debug_out/<session>)
  const [sessionName, setSessionName] = useState("");
  const [liveModalOpen, setLiveModalOpen] = useState(false);

  // Sync defaults once config loads
  useEffect(() => {
    if (!config) return;
    const resolveInt = (primary: number | undefined, rawEnv: string | number | undefined, fallback: number) => {
      if (typeof primary === "number" && Number.isFinite(primary)) return primary;
      const parsed = Number(String(rawEnv ?? "").replace(/_/g, ""));
      return Number.isFinite(parsed) && String(rawEnv ?? "").trim() !== "" ? parsed : fallback;
    };
    setMinGold(resolveInt(config.min_gold, config.cocbot_min_gold, config.defaults?.cocbot_min_gold ?? 150000));
    setMinElixir(resolveInt(config.min_elixir, config.cocbot_min_elixir, config.defaults?.cocbot_min_elixir ?? 150000));
    setMinDe(
      resolveInt(config.min_dark_elixir, config.cocbot_min_dark_elixir, config.defaults?.cocbot_min_dark_elixir ?? 0),
    );
    setMaxSkips(Math.max(1, resolveInt(config.max_skips, config.cocbot_max_skips, config.defaults?.cocbot_max_skips ?? 30)));
  }, [config]);

  const buildPayload = (liveConfirm?: string): RunStartRequest => {
    const trimmedSession = sessionName.trim();
    const debugOut = trimmedSession
      ? trimmedSession.startsWith("debug_out/")
        ? trimmedSession
        : `debug_out/${trimmedSession}`
      : undefined;

    const payload: RunStartRequest = {
      mode,
      live,
      live_confirm: live ? liveConfirm : undefined,
      loop,
      auto_nav: autoNav,
      debug_out: debugOut,
      serial: preflight?.adb.serial ?? undefined,
      no_memory: !useMemory,
    };

    if (mode === "builder") {
      payload.bb_max_stage = bbMaxStage;
      payload.bb_fast_deploy = bbFastDeploy;
    } else {
      payload.min_gold = minGold;
      payload.min_elixir = minElixir;
      payload.min_de = minDe;
      payload.max_skips = Math.max(1, maxSkips);
    }

    return payload;
  };

  const handleLaunchClick = () => {
    if (live) {
      setLiveModalOpen(true);
      return;
    }
    void onStartRun(buildPayload());
  };

  const handleConfirmLive = async () => {
    await onStartRun(buildPayload("ya"));
    setLiveModalOpen(false);
  };

  const cal = preflight?.calibration;
  const swapTargets = cal?.bb_swap_targets ?? 0;
  const controlsDisabled = status.running || starting;

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[340px_minmax(0,1fr)]">
      {/* LEFT COLUMN: Launch Control + Calibration Summary */}
      <div className="flex flex-col gap-4">
        <section className="rounded-[6px] border border-[#232933] bg-[#111419]">
          <div className="flex items-center justify-between border-b border-[#232933] px-4 py-3">
            <h1 className="text-sm font-semibold text-[#F1F5F9]">Launch Control</h1>
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#64748B]">
              {status.running ? "LOCKED · ACTIVE" : "READY"}
            </span>
          </div>

          <div className="space-y-4 p-4">
            {/* Mode Switcher */}
            <div className="space-y-1.5">
              <label className="block text-[11px] font-medium text-[#94A3B8]">
                Battle Mode
              </label>
              <div className="grid grid-cols-2 gap-1.5 rounded-[4px] border border-[#232933] bg-[#0B0D10] p-1">
                <button
                  type="button"
                  disabled={controlsDisabled}
                  onClick={() => setMode("builder")}
                  className={`flex items-center justify-center gap-1.5 rounded-[3px] px-2.5 py-2 text-xs font-semibold transition-colors disabled:opacity-50 ${
                    mode === "builder"
                      ? "border border-[#38BDF8]/40 bg-[#38BDF8]/12 text-[#38BDF8]"
                      : "border border-transparent text-[#94A3B8] hover:text-[#F1F5F9]"
                  }`}
                >
                  <Hammer size={14} weight={mode === "builder" ? "duotone" : "regular"} />
                  Builder Base
                </button>
                <button
                  type="button"
                  disabled={controlsDisabled}
                  onClick={() => setMode("home")}
                  className={`flex items-center justify-center gap-1.5 rounded-[3px] px-2.5 py-2 text-xs font-semibold transition-colors disabled:opacity-50 ${
                    mode === "home"
                      ? "border border-[#D9A441]/45 bg-[#D9A441]/12 text-[#D9A441]"
                      : "border border-transparent text-[#94A3B8] hover:text-[#F1F5F9]"
                  }`}
                >
                  <CastleTurret size={14} weight={mode === "home" ? "duotone" : "regular"} />
                  Home Village
                </button>
              </div>
            </div>

            {/* Execution Mode Switcher */}
            <div className="space-y-1.5">
              <label className="block text-[11px] font-medium text-[#94A3B8]">
                Execution Target
              </label>
              <div className="grid grid-cols-2 gap-1.5 rounded-[4px] border border-[#232933] bg-[#0B0D10] p-1">
                <button
                  type="button"
                  disabled={controlsDisabled}
                  onClick={() => setLive(false)}
                  className={`rounded-[3px] px-2.5 py-1.5 text-xs font-semibold transition-colors disabled:opacity-50 ${
                    !live
                      ? "border border-[#F59E0B]/40 bg-[#F59E0B]/12 text-[#F59E0B]"
                      : "border border-transparent text-[#94A3B8] hover:text-[#F1F5F9]"
                  }`}
                >
                  Dry-Run (Safe)
                </button>
                <button
                  type="button"
                  disabled={controlsDisabled}
                  onClick={() => setLive(true)}
                  className={`rounded-[3px] px-2.5 py-1.5 text-xs font-semibold transition-colors disabled:opacity-50 ${
                    live
                      ? "border border-[#EF4444]/50 bg-[#EF4444]/15 text-[#FCA5A5]"
                      : "border border-transparent text-[#94A3B8] hover:text-[#F1F5F9]"
                  }`}
                >
                  Live (Tap HP)
                </button>
              </div>

              {live && (
                <div className="flex items-start gap-2 rounded-[4px] border border-[#F59E0B]/35 bg-[#F59E0B]/8 px-2.5 py-2 text-[11px] leading-snug text-[#FDE68A]">
                  <Warning size={14} weight="duotone" className="mt-0.5 shrink-0 text-[#F59E0B]" />
                  <span>
                    Live mode dispatches ADB tap inputs to your connected device. Confirmation modal
                    required before start.
                  </span>
                </div>
              )}
            </div>

            {/* Core Pipeline Toggles */}
            <div className="divide-y divide-[#232933]/80 rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-1">
              <SwitchToggle
                checked={loop}
                onChange={setLoop}
                disabled={controlsDisabled}
                label="Continuous Loop"
                sublabel="--loop"
                accent={mode === "builder" ? "cyan" : "gold"}
              />
              <SwitchToggle
                checked={autoNav}
                onChange={setAutoNav}
                disabled={controlsDisabled}
                label="Auto-Nav"
                sublabel="--auto-nav"
                accent={mode === "builder" ? "cyan" : "gold"}
              />
              <SwitchToggle
                checked={useMemory}
                onChange={setUseMemory}
                disabled={controlsDisabled}
                label="Strategy Memory"
                sublabel={useMemory ? "Adaptive episodes ON" : "--no-memory"}
                accent="emerald"
              />
            </div>

            {/* Contextual Options */}
            {mode === "builder" ? (
              <div className="space-y-3 rounded-[4px] border border-[#232933] bg-[#171B22]/55 p-3">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-[#CBD5E1]">
                    Builder Base Options
                  </span>
                  <span className="font-mono text-[10px] text-[#38BDF8]">BB TACTICAL</span>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#E2E8F0]">Max Stage</div>
                    <div className="font-mono text-[10px] text-[#64748B]">--bb-max-stage</div>
                  </div>
                  <div className="inline-flex rounded-[4px] border border-[#232933] bg-[#0B0D10] p-0.5">
                    {([1, 2] as const).map((stg) => (
                      <button
                        key={stg}
                        type="button"
                        disabled={controlsDisabled}
                        onClick={() => setBbMaxStage(stg)}
                        className={`rounded-[3px] px-3 py-1 font-mono text-xs font-semibold tabular-nums transition-colors ${
                          bbMaxStage === stg
                            ? "bg-[#38BDF8]/15 text-[#38BDF8]"
                            : "text-[#94A3B8] hover:text-[#F1F5F9]"
                        }`}
                      >
                        Stage {stg}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="border-t border-[#232933]/80 pt-2">
                  <SwitchToggle
                    checked={bbFastDeploy}
                    onChange={setBbFastDeploy}
                    disabled={controlsDisabled}
                    label="Fast Deploy"
                    sublabel="--bb-fast-deploy"
                    accent="cyan"
                  />
                </div>
              </div>
            ) : (
              <div className="space-y-2.5 rounded-[4px] border border-[#232933] bg-[#171B22]/55 p-3">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-[#CBD5E1]">
                    Home Village Loot Filter
                  </span>
                  <span className="font-mono text-[10px] text-[#D9A441]">HV FARMING</span>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div className="space-y-1">
                    <label
                      htmlFor="cc-min-gold"
                      className="block text-[11px] font-medium text-[#94A3B8]"
                    >
                      Min Gold
                    </label>
                    <input
                      id="cc-min-gold"
                      type="number"
                      min={0}
                      step={50000}
                      disabled={controlsDisabled}
                      value={minGold}
                      onChange={(e) => setMinGold(Math.max(0, Number(e.target.value) || 0))}
                      className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none disabled:opacity-50"
                    />
                  </div>
                  <div className="space-y-1">
                    <label
                      htmlFor="cc-min-elixir"
                      className="block text-[11px] font-medium text-[#94A3B8]"
                    >
                      Min Elixir
                    </label>
                    <input
                      id="cc-min-elixir"
                      type="number"
                      min={0}
                      step={50000}
                      disabled={controlsDisabled}
                      value={minElixir}
                      onChange={(e) => setMinElixir(Math.max(0, Number(e.target.value) || 0))}
                      className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none disabled:opacity-50"
                    />
                  </div>
                  <div className="space-y-1">
                    <label
                      htmlFor="cc-min-de"
                      className="block text-[11px] font-medium text-[#94A3B8]"
                    >
                      Min Dark Elixir
                    </label>
                    <input
                      id="cc-min-de"
                      type="number"
                      min={0}
                      step={500}
                      disabled={controlsDisabled}
                      value={minDe}
                      onChange={(e) => setMinDe(Math.max(0, Number(e.target.value) || 0))}
                      className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none disabled:opacity-50"
                    />
                  </div>
                  <div className="space-y-1">
                    <label
                      htmlFor="cc-max-skips"
                      className="block text-[11px] font-medium text-[#94A3B8]"
                    >
                      Max Skips
                    </label>
                    <input
                      id="cc-max-skips"
                      type="number"
                      min={1}
                      max={200}
                      disabled={controlsDisabled}
                      value={maxSkips}
                      onChange={(e) => setMaxSkips(Math.max(1, Number(e.target.value) || 1))}
                      className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none disabled:opacity-50"
                    />
                  </div>
                </div>
              </div>
            )}

            {/* Output Session Name */}
            <div className="space-y-1.5">
              <label
                htmlFor="cc-session-name"
                className="block text-[11px] font-medium text-[#94A3B8]"
              >
                Session Output Folder
              </label>
              <div className="flex items-center rounded-[4px] border border-[#232933] bg-[#0B0D10] focus-within:border-[#D9A441]/60">
                <span className="shrink-0 border-r border-[#232933] px-2.5 py-1.5 font-mono text-[11px] text-[#64748B]">
                  debug_out/
                </span>
                <input
                  id="cc-session-name"
                  type="text"
                  disabled={controlsDisabled}
                  value={sessionName}
                  onChange={(e) => setSessionName(e.target.value)}
                  placeholder="auto-session"
                  className="min-w-0 flex-1 bg-transparent px-2.5 py-1.5 font-mono text-xs text-[#F1F5F9] placeholder:text-[#64748B] focus:outline-none disabled:opacity-50"
                />
              </div>
            </div>

            {/* Primary CTA Button */}
            <button
              type="button"
              disabled={controlsDisabled}
              onClick={handleLaunchClick}
              className={`flex w-full items-center justify-center gap-2 whitespace-nowrap rounded-[4px] px-4 py-2.5 text-xs font-bold tracking-wide transition-colors active:scale-[0.99] disabled:cursor-not-allowed disabled:opacity-45 ${
                live
                  ? "bg-[#EF4444] text-white hover:bg-[#DC2626]"
                  : "bg-[#D9A441] text-[#0B0D10] hover:bg-[#E5B65B]"
              }`}
            >
              {live ? (
                <ShieldWarning size={16} weight="fill" />
              ) : (
                <Play size={15} weight="fill" />
              )}
              {status.running
                ? "Bot Session Active"
                : starting
                  ? "Starting Session..."
                  : live
                    ? "Start Live Attack"
                    : "Start Dry-Run"}
            </button>
          </div>
        </section>

        {/* Compact Calibration Readiness Strip */}
        <section className="rounded-[6px] border border-[#232933] bg-[#111419] p-3.5">
          <div className="mb-2.5 flex items-center justify-between">
            <span className="text-xs font-semibold text-[#F1F5F9]">Calibration Readiness</span>
            <span className="font-mono text-[10px] tabular-nums text-[#64748B]">
              {cal ? `${cal.hv_buildings_count} HV · ${cal.bb_buildings_count} BB` : "--"}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2">
            {[
              {
                label: "HV UI",
                ok: Boolean(cal?.hv_ui),
                value: cal?.hv_ui ? "READY" : "MISSING",
              },
              {
                label: "BB UI",
                ok: Boolean(cal?.bb_ui),
                value: cal?.bb_ui ? "READY" : "MISSING",
              },
              {
                label: "BB Swap",
                ok: Boolean(cal?.bb_swap) && swapTargets >= 7,
                warn: swapTargets > 0 && swapTargets < 7,
                value: `${swapTargets}/7`,
              },
              {
                label: "Notif Guard",
                ok: Boolean(cal?.notification_guard),
                value: cal?.notification_guard ? "ACTIVE" : "OFF",
              },
            ].map((item) => (
              <div
                key={item.label}
                className="flex items-center justify-between rounded-[4px] border border-[#232933] bg-[#0B0D10] px-2.5 py-2"
              >
                <span className="text-[11px] text-[#94A3B8]">{item.label}</span>
                <span
                  className={`inline-flex items-center gap-1 font-mono text-[10px] font-semibold tabular-nums ${
                    item.ok
                      ? "text-[#22C55E]"
                      : item.warn
                        ? "text-[#F59E0B]"
                        : "text-[#EF4444]"
                  }`}
                >
                  {item.ok ? (
                    <CheckCircle size={12} weight="fill" />
                  ) : item.warn ? (
                    <Warning size={12} weight="fill" />
                  ) : (
                    <XCircle size={12} weight="fill" />
                  )}
                  {item.value}
                </span>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* RIGHT COLUMN: State Stepper + Tactical Viewport + Live Telemetry Terminal */}
      <div className="flex min-w-0 flex-col gap-4">
        <StateStepper status={status} />

        <TacticalViewport
          liveOverlayPath={status.latest_overlay}
          fallbackOverlayPath={latestHistoryOverlay?.path ?? null}
          fallbackOverlayLabel={latestHistoryOverlay?.label}
          overlayVersion={overlayVersion}
          adbConnected={preflight?.adb.status === "ready"}
        />

        <TelemetryTerminal logs={logs} wsState={wsState} onClear={onClearLogs} />
      </div>

      {/* Mandatory Live Attack Confirmation Modal */}
      <ConfirmTextModal
        open={liveModalOpen}
        title="Confirm Live Attack Execution"
        description="Live mode will send real ADB tap and swipe inputs to your connected Android device running Clash of Clans. Ensure the device is in landscape mode and on the intended village before proceeding."
        requiredText="ya"
        confirmLabel="Execute Live Attack"
        busy={starting}
        summaryRows={[
          {
            label: "Mode",
            value: mode === "builder" ? `Builder Base (Max Stage ${bbMaxStage})` : "Home Village",
          },
          { label: "Device", value: preflight?.adb.serial || "Default ADB device" },
          {
            label: "Automation",
            value: `${loop ? "Loop ON" : "Single Run"} · ${autoNav ? "Auto-Nav ON" : "Auto-Nav OFF"}`,
          },
          {
            label: "Output Folder",
            value: sessionName.trim() ? `debug_out/${sessionName.trim()}` : "Auto timestamp",
          },
        ]}
        onCancel={() => setLiveModalOpen(false)}
        onConfirm={() => void handleConfirmLive()}
      />
    </div>
  );
}
