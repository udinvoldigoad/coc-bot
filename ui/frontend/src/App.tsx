import { useCallback, useEffect, useState } from "react";
import { CommandCenterView } from "./components/command/CommandCenterView";
import { BattleHistoryView } from "./components/history/BattleHistoryView";
import { Sidebar } from "./components/layout/Sidebar";
import { TopPreflightBar } from "./components/layout/TopPreflightBar";
import { StrategyMemoryView } from "./components/memory/StrategyMemoryView";
import { SettingsView } from "./components/settings/SettingsView";
import { ToastStack } from "./components/ui/ToastStack";
import { useLiveSocket } from "./hooks/useLiveSocket";
import { api } from "./lib/api";
import { formatTimestampShort } from "./lib/format";
import type {
  ConfigResponse,
  HealthResponse,
  NavTab,
  PreflightResponse,
  RunStartRequest,
  ToastItem,
} from "./types/api";

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("command");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [preflight, setPreflight] = useState<PreflightResponse | null>(null);
  const [preflightLoading, setPreflightLoading] = useState(false);
  const [config, setConfig] = useState<ConfigResponse | null>(null);
  const [latestHistoryOverlay, setLatestHistoryOverlay] = useState<{
    path: string;
    label: string;
  } | null>(null);

  const [starting, setStarting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [refreshToken, setRefreshToken] = useState(0);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const notify = useCallback(
    (tone: ToastItem["tone"], title: string, detail?: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, tone, title, detail }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4500);
    },
    [],
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const loadLatestOverlayFromHistory = useCallback(async () => {
    try {
      const hist = await api.getHistory({ limit: 10 });
      const withOverlay = hist.items.find((item) => Boolean(item.overlay_path));
      if (withOverlay && withOverlay.overlay_path) {
        setLatestHistoryOverlay({
          path: withOverlay.overlay_path,
          label: `${withOverlay.session} · ${formatTimestampShort(withOverlay.timestamp)}`,
        });
      }
    } catch {
      // ignore when backend offline
    }
  }, []);

  const handleRunFinished = useCallback(() => {
    setRefreshToken((n) => n + 1);
    void loadLatestOverlayFromHistory();
  }, [loadLatestOverlayFromHistory]);

  const { status, logs, wsState, overlayVersion, clearLogs, updateStatusLocal } =
    useLiveSocket(handleRunFinished);

  const loadPreflight = useCallback(async () => {
    setPreflightLoading(true);
    try {
      const pf = await api.getPreflight();
      setPreflight(pf);
    } catch {
      // Keep last preflight or null if server unreachable
    } finally {
      setPreflightLoading(false);
    }
  }, []);

  useEffect(() => {
    void api.getHealth().then(setHealth).catch(() => setHealth(null));
    void loadPreflight();
    void api.getConfig().then(setConfig).catch(() => {});
    void loadLatestOverlayFromHistory();
  }, [loadPreflight, loadLatestOverlayFromHistory]);

  // Periodic preflight refresh every 30s when idle so ADB/9Router status stays accurate
  useEffect(() => {
    const id = window.setInterval(() => {
      void loadPreflight();
    }, 30000);
    return () => window.clearInterval(id);
  }, [loadPreflight]);

  const handleStartRun = async (payload: RunStartRequest) => {
    setStarting(true);
    try {
      const nextStatus = await api.startRun(payload);
      updateStatusLocal(nextStatus);
      notify(
        payload.live ? "warning" : "success",
        payload.live ? "Live Attack Launched" : "Dry-Run Launched",
        `Mode: ${payload.mode === "builder" ? "Builder Base" : "Home Village"}`,
      );
    } catch (err) {
      notify(
        "error",
        "Launch Failed",
        err instanceof Error ? err.message : "Could not start bot session",
      );
    } finally {
      setStarting(false);
    }
  };

  const handleEmergencyStop = async () => {
    setStopping(true);
    try {
      const nextStatus = await api.stopRun();
      updateStatusLocal(nextStatus);
      setRefreshToken((n) => n + 1);
      notify("warning", "Emergency Stop Sent", "Bot process termination requested.");
    } catch (err) {
      notify(
        "error",
        "Stop Failed",
        err instanceof Error ? err.message : "Could not stop running process",
      );
    } finally {
      setStopping(false);
    }
  };

  return (
    <div className="flex min-h-[100dvh] flex-col bg-[#0B0D10] text-[#F1F5F9] lg:flex-row">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        wsState={wsState}
        running={status.running}
        liveMode={status.live}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopPreflightBar
          preflight={preflight}
          preflightLoading={preflightLoading}
          onRefreshPreflight={() => void loadPreflight()}
          status={status}
          stopping={stopping}
          onEmergencyStop={() => void handleEmergencyStop()}
          onOpenSettings={setActiveTab}
        />

        <main className="mx-auto w-full max-w-[1600px] flex-1 p-4 lg:p-5">
          {activeTab === "command" && (
            <CommandCenterView
              status={status}
              logs={logs}
              wsState={wsState}
              overlayVersion={overlayVersion}
              preflight={preflight}
              config={config}
              latestHistoryOverlay={latestHistoryOverlay}
              starting={starting}
              onStartRun={handleStartRun}
              onClearLogs={clearLogs}
            />
          )}

          {activeTab === "history" && <BattleHistoryView refreshToken={refreshToken} />}

          {activeTab === "memory" && (
            <StrategyMemoryView refreshToken={refreshToken} onNotify={notify} />
          )}

          {activeTab === "settings" && (
            <SettingsView
              config={config}
              preflight={preflight}
              health={health}
              preflightLoading={preflightLoading}
              onRefreshPreflight={() => void loadPreflight()}
              onConfigSaved={setConfig}
              onNotify={notify}
            />
          )}
        </main>
      </div>

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
