import { useEffect, useState } from "react";
import {
  ArrowsClockwise,
  CheckCircle,
  Cpu,
  DeviceMobile,
  FloppyDisk,
  Key,
  PlugsConnected,
  Warning,
  XCircle,
} from "@phosphor-icons/react";
import { api } from "../../lib/api";
import type {
  AdbDeviceEntry,
  ConfigResponse,
  ConfigUpdateRequest,
  HealthResponse,
  PreflightResponse,
  TestLlmResponse,
} from "../../types/api";

interface SettingsViewProps {
  config: ConfigResponse | null;
  preflight: PreflightResponse | null;
  health: HealthResponse | null;
  preflightLoading: boolean;
  onRefreshPreflight: () => void;
  onConfigSaved: (updated: ConfigResponse) => void;
  onNotify: (tone: "success" | "warning" | "error" | "info", title: string, detail?: string) => void;
}

function formatDeviceEntry(dev: string | AdbDeviceEntry): {
  serial: string;
  meta: string;
} {
  if (typeof dev === "string") {
    return { serial: dev, meta: "connected" };
  }
  return {
    serial: dev.serial || "unknown",
    meta: [dev.model, dev.state].filter(Boolean).join(" · ") || "device",
  };
}

export function SettingsView({
  config,
  preflight,
  health,
  preflightLoading,
  onRefreshPreflight,
  onConfigSaved,
  onNotify,
}: SettingsViewProps) {
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [timeoutS, setTimeoutS] = useState<number>(30);
  const [reasoningEffort, setReasoningEffort] = useState("medium");
  const [minGold, setMinGold] = useState<number>(300000);
  const [minElixir, setMinElixir] = useState<number>(300000);
  const [minDarkElixir, setMinDarkElixir] = useState<number>(0);
  const [maxSkips, setMaxSkips] = useState<number>(15);

  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<TestLlmResponse | null>(null);

  useEffect(() => {
    if (!config) return;
    setBaseUrl(config.llm_base_url || "");
    setModel(config.llm_model || "");
    setApiKeyInput("");
    const parsedTimeout =
      typeof config.llm_timeout_s_num === "number"
        ? config.llm_timeout_s_num
        : Number(config.llm_timeout_s);
    setTimeoutS(Number.isFinite(parsedTimeout) && parsedTimeout > 0 ? parsedTimeout : 30);
    setReasoningEffort(config.llm_reasoning_effort ?? "");
    const resolveInt = (primary: number | undefined, rawEnv: string | number | undefined, fallback: number) => {
      if (typeof primary === "number" && Number.isFinite(primary)) return primary;
      const parsed = Number(String(rawEnv ?? "").replace(/_/g, ""));
      return Number.isFinite(parsed) && String(rawEnv ?? "").trim() !== "" ? parsed : fallback;
    };
    setMinGold(resolveInt(config.min_gold, config.cocbot_min_gold, config.defaults?.cocbot_min_gold ?? 150000));
    setMinElixir(resolveInt(config.min_elixir, config.cocbot_min_elixir, config.defaults?.cocbot_min_elixir ?? 150000));
    setMinDarkElixir(
      resolveInt(config.min_dark_elixir, config.cocbot_min_dark_elixir, config.defaults?.cocbot_min_dark_elixir ?? 0),
    );
    setMaxSkips(Math.max(1, resolveInt(config.max_skips, config.cocbot_max_skips, config.defaults?.cocbot_max_skips ?? 30)));
  }, [config]);

  const handleTestLlm = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const payload: {
        base_url?: string;
        model?: string;
        api_key?: string;
        llm_base_url?: string;
        llm_model?: string;
        llm_api_key?: string;
      } = {
        base_url: baseUrl.trim() || undefined,
        model: model.trim() || undefined,
        llm_base_url: baseUrl.trim() || undefined,
        llm_model: model.trim() || undefined,
      };
      if (apiKeyInput.trim()) {
        payload.api_key = apiKeyInput.trim();
        payload.llm_api_key = apiKeyInput.trim();
      }
      const res = await api.testLlm(payload);
      setTestResult(res);
      if (res.online) {
        onNotify(
          "success",
          "9Router Connection Verified",
          `${res.models.length} models reachable in ${Math.round(res.latency_ms ?? 0)}ms.`,
        );
      } else {
        onNotify("error", "9Router Unreachable", res.error || "Endpoint did not respond.");
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Test connection failed";
      setTestResult({ online: false, latency_ms: null, models: [], error: msg });
      onNotify("error", "Connection Test Error", msg);
    } finally {
      setTesting(false);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const body: ConfigUpdateRequest = {
        llm_base_url: baseUrl.trim(),
        llm_model: model.trim(),
        llm_timeout_s: timeoutS,
        llm_reasoning_effort: reasoningEffort,
        cocbot_min_gold: minGold,
        cocbot_min_elixir: minElixir,
        cocbot_min_dark_elixir: minDarkElixir,
        cocbot_max_skips: Math.max(1, maxSkips),
      };
      // Only transmit new secret when user explicitly typed one (never overwrite with empty/masked)
      if (apiKeyInput.trim().length > 0) {
        body.llm_api_key = apiKeyInput.trim();
      }

      const updated = await api.updateConfig(body);
      onConfigSaved(updated);
      setApiKeyInput("");
      onNotify("success", "Configuration Saved", "Updated .env and default loot parameters.");
      onRefreshPreflight();
    } catch (err) {
      onNotify(
        "error",
        "Save Failed",
        err instanceof Error ? err.message : "Could not save configuration",
      );
    } finally {
      setSaving(false);
    }
  };

  const cal = preflight?.calibration;
  const adb = preflight?.adb;
  const swapTargets = cal?.bb_swap_targets ?? 0;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-base font-semibold text-[#F1F5F9]">Settings & Diagnostics</h1>
        <p className="text-xs text-[#94A3B8]">
          9Router LLM endpoint configuration, Home Village loot defaults, and system calibration
          checks
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        {/* LEFT: .env & Loot Defaults Form */}
        <form
          onSubmit={(e) => void handleSave(e)}
          className="flex flex-col rounded-[6px] border border-[#232933] bg-[#111419]"
        >
          <div className="flex items-center justify-between border-b border-[#232933] px-5 py-3.5">
            <div className="flex items-center gap-2">
              <Cpu size={16} weight="duotone" className="text-[#D9A441]" />
              <h2 className="text-sm font-semibold text-[#F1F5F9]">
                LLM Endpoint & Loot Configuration
              </h2>
            </div>
            <span className="font-mono text-[10px] text-[#64748B]">ATOMIC .ENV WRITE</span>
          </div>

          <div className="space-y-5 p-5">
            {/* LLM Section */}
            <div className="space-y-3.5">
              <div className="text-xs font-semibold text-[#CBD5E1]">9Router / LLM Gateway</div>

              <div className="space-y-1.5">
                <label
                  htmlFor="cfg-base-url"
                  className="block text-xs font-medium text-[#94A3B8]"
                >
                  LLM_BASE_URL
                </label>
                <input
                  id="cfg-base-url"
                  type="url"
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  placeholder="http://127.0.0.1:20128/v1"
                  className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs text-[#F1F5F9] placeholder:text-[#64748B] focus:border-[#D9A441]/60 focus:outline-none"
                />
              </div>

              <div className="space-y-1.5">
                <label
                  htmlFor="cfg-model"
                  className="block text-xs font-medium text-[#94A3B8]"
                >
                  LLM_MODEL
                </label>
                <input
                  id="cfg-model"
                  type="text"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="cx/gpt-5.4"
                  className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs text-[#F1F5F9] placeholder:text-[#64748B] focus:border-[#D9A441]/60 focus:outline-none"
                />
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="cfg-api-key"
                    className="block text-xs font-medium text-[#94A3B8]"
                  >
                    LLM_API_KEY
                  </label>
                  <span
                    className={`inline-flex items-center gap-1 font-mono text-[10px] ${
                      config?.api_key_set ? "text-[#22C55E]" : "text-[#F59E0B]"
                    }`}
                  >
                    <Key size={11} />
                    {config?.api_key_set ? "STORED IN .ENV" : "NOT SET"}
                  </span>
                </div>
                <input
                  id="cfg-api-key"
                  type="password"
                  autoComplete="new-password"
                  value={apiKeyInput}
                  onChange={(e) => setApiKeyInput(e.target.value)}
                  placeholder={
                    config?.api_key_set
                      ? `${config.api_key_masked || "••••••••"} (leave blank to keep existing)`
                      : "Enter API key..."
                  }
                  className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs text-[#F1F5F9] placeholder:text-[#64748B] focus:border-[#D9A441]/60 focus:outline-none"
                />
                <p className="text-[11px] text-[#64748B]">
                  Raw API keys are never returned by the server. Leave blank to preserve the stored
                  key.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <label
                    htmlFor="cfg-timeout"
                    className="block text-xs font-medium text-[#94A3B8]"
                  >
                    LLM_TIMEOUT_S
                  </label>
                  <input
                    id="cfg-timeout"
                    type="number"
                    min={5}
                    max={300}
                    value={timeoutS}
                    onChange={(e) => setTimeoutS(Math.max(5, Number(e.target.value) || 30))}
                    className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none"
                  />
                </div>

                <div className="space-y-1.5">
                  <label
                    htmlFor="cfg-effort"
                    className="block text-xs font-medium text-[#94A3B8]"
                  >
                    LLM_REASONING_EFFORT
                  </label>
                  <select
                    id="cfg-effort"
                    value={reasoningEffort}
                    onChange={(e) => setReasoningEffort(e.target.value)}
                    className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none"
                  >
                    <option value="">default (unset)</option>
                    <option value="none">none</option>
                    <option value="minimal">minimal</option>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                  </select>
                </div>
              </div>

              {/* Test 9Router Button + Inline Result */}
              <div className="space-y-2.5 pt-1">
                <button
                  type="button"
                  disabled={testing}
                  onClick={() => void handleTestLlm()}
                  className="inline-flex items-center gap-1.5 rounded-[4px] border border-[#313A47] bg-[#171B22] px-3.5 py-2 text-xs font-semibold text-[#F1F5F9] transition-colors hover:border-[#D9A441]/50 hover:bg-[#1D222B] disabled:opacity-45"
                >
                  <PlugsConnected size={15} className="text-[#D9A441]" />
                  {testing ? "Testing 9Router Connection..." : "Test 9Router Connection"}
                </button>

                {testResult && (
                  <div
                    className={`rounded-[4px] border p-3 text-xs ${
                      testResult.online
                        ? "border-[#22C55E]/35 bg-[#22C55E]/8"
                        : "border-[#EF4444]/40 bg-[#EF4444]/10"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`inline-flex items-center gap-1.5 font-mono text-[11px] font-semibold ${
                          testResult.online ? "text-[#22C55E]" : "text-[#FCA5A5]"
                        }`}
                      >
                        {testResult.online ? (
                          <CheckCircle size={14} weight="fill" />
                        ) : (
                          <XCircle size={14} weight="fill" />
                        )}
                        {testResult.online ? "ENDPOINT ONLINE" : "CONNECTION FAILED"}
                      </span>
                      {testResult.latency_ms !== null && (
                        <span className="font-mono text-[11px] tabular-nums text-[#CBD5E1]">
                          {Math.round(testResult.latency_ms)} ms
                        </span>
                      )}
                    </div>

                    {testResult.error && (
                      <div className="mt-1.5 font-mono text-[11px] text-[#FCA5A5]">
                        {testResult.error}
                      </div>
                    )}

                    {testResult.models.length > 0 && (
                      <div className="mt-2.5 space-y-1.5">
                        <div className="font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                          Available Models ({testResult.models.length}) — click to select
                        </div>
                        <div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
                          {testResult.models.map((m) => (
                            <button
                              key={m}
                              type="button"
                              onClick={() => setModel(m)}
                              className={`rounded-[3px] border px-2 py-0.5 font-mono text-[10px] transition-colors ${
                                model === m
                                  ? "border-[#D9A441] bg-[#D9A441]/15 text-[#D9A441]"
                                  : "border-[#232933] bg-[#0B0D10] text-[#CBD5E1] hover:border-[#313A47]"
                              }`}
                            >
                              {m}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>

            {/* Home Village Loot Defaults */}
            <div className="space-y-3 border-t border-[#232933] pt-5">
              <div className="text-xs font-semibold text-[#CBD5E1]">
                Home Village Default Loot Thresholds
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <label
                    htmlFor="cfg-min-gold"
                    className="block text-xs font-medium text-[#94A3B8]"
                  >
                    Min Gold
                  </label>
                  <input
                    id="cfg-min-gold"
                    type="number"
                    min={0}
                    step={50000}
                    value={minGold}
                    onChange={(e) => setMinGold(Math.max(0, Number(e.target.value) || 0))}
                    className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none"
                  />
                </div>
                <div className="space-y-1.5">
                  <label
                    htmlFor="cfg-min-elixir"
                    className="block text-xs font-medium text-[#94A3B8]"
                  >
                    Min Elixir
                  </label>
                  <input
                    id="cfg-min-elixir"
                    type="number"
                    min={0}
                    step={50000}
                    value={minElixir}
                    onChange={(e) => setMinElixir(Math.max(0, Number(e.target.value) || 0))}
                    className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none"
                  />
                </div>
                <div className="space-y-1.5">
                  <label
                    htmlFor="cfg-min-de"
                    className="block text-xs font-medium text-[#94A3B8]"
                  >
                    Min Dark Elixir
                  </label>
                  <input
                    id="cfg-min-de"
                    type="number"
                    min={0}
                    step={500}
                    value={minDarkElixir}
                    onChange={(e) => setMinDarkElixir(Math.max(0, Number(e.target.value) || 0))}
                    className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none"
                  />
                </div>
                <div className="space-y-1.5">
                  <label
                    htmlFor="cfg-max-skips"
                    className="block text-xs font-medium text-[#94A3B8]"
                  >
                    Max Skips
                  </label>
                  <input
                    id="cfg-max-skips"
                    type="number"
                    min={1}
                    max={200}
                    value={maxSkips}
                    onChange={(e) => setMaxSkips(Math.max(1, Number(e.target.value) || 1))}
                    className="w-full rounded-[4px] border border-[#232933] bg-[#0B0D10] px-3 py-2 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#D9A441]/60 focus:outline-none"
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="mt-auto flex items-center justify-end border-t border-[#232933] px-5 py-3.5">
            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-1.5 rounded-[4px] bg-[#D9A441] px-4 py-2 text-xs font-bold text-[#0B0D10] transition-colors hover:bg-[#E5B65B] active:scale-[0.98] disabled:opacity-45"
            >
              <FloppyDisk size={15} weight="fill" />
              {saving ? "Saving..." : "Save Configuration"}
            </button>
          </div>
        </form>

        {/* RIGHT: System Diagnostics Grid */}
        <div className="flex flex-col gap-4">
          <section className="rounded-[6px] border border-[#232933] bg-[#111419]">
            <div className="flex items-center justify-between border-b border-[#232933] px-4 py-3">
              <h2 className="text-sm font-semibold text-[#F1F5F9]">System Diagnostics</h2>
              <button
                type="button"
                onClick={onRefreshPreflight}
                disabled={preflightLoading}
                className="inline-flex items-center gap-1.5 rounded-[4px] border border-[#232933] bg-[#171B22] px-2.5 py-1 text-xs font-medium text-[#CBD5E1] hover:border-[#313A47] hover:text-[#F1F5F9] disabled:opacity-45"
              >
                <ArrowsClockwise
                  size={13}
                  className={preflightLoading ? "animate-spin text-[#D9A441]" : ""}
                />
                Re-scan
              </button>
            </div>

            <div className="grid grid-cols-1 gap-2.5 p-4 sm:grid-cols-2">
              {[
                {
                  title: "Home Village UI Templates",
                  status: cal?.hv_ui ? "CALIBRATED" : "MISSING",
                  state: cal?.hv_ui ? "ok" : "err",
                  detail: `${cal?.hv_buildings_count ?? 0} building templates`,
                },
                {
                  title: "Builder Base UI Templates",
                  status: cal?.bb_ui ? "CALIBRATED" : "MISSING",
                  state: cal?.bb_ui ? "ok" : "err",
                  detail: `${cal?.bb_buildings_count ?? 0} building templates`,
                },
                {
                  title: "BB Auto-Swap Templates",
                  status: `${swapTargets}/7 TARGETS`,
                  state: cal?.bb_swap && swapTargets >= 7 ? "ok" : swapTargets > 0 ? "warn" : "err",
                  detail: cal?.bb_swap ? "Swap detector enabled" : "Calibration incomplete",
                },
                {
                  title: "uiautomator2 Driver",
                  status: cal?.uiautomator2_installed ? "INSTALLED" : "NOT FOUND",
                  state: cal?.uiautomator2_installed ? "ok" : "warn",
                  detail: "Optional low-latency touch backend",
                },
                {
                  title: "Notification Banner Guard",
                  status: cal?.notification_guard ? "ARMED" : "INACTIVE",
                  state: cal?.notification_guard ? "ok" : "warn",
                  detail: "Prevents tap misclicks during popups",
                },
                {
                  title: "Backend Runtime",
                  status: health?.ok ? `v${health.version}` : "OFFLINE",
                  state: health?.ok ? "ok" : "err",
                  detail: health?.repo_root || "No workspace path reported",
                },
              ].map((card) => (
                <div
                  key={card.title}
                  className="rounded-[4px] border border-[#232933] bg-[#0B0D10] p-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-medium text-[#E2E8F0]">{card.title}</span>
                    {card.state === "ok" ? (
                      <CheckCircle size={15} weight="fill" className="shrink-0 text-[#22C55E]" />
                    ) : card.state === "warn" ? (
                      <Warning size={15} weight="fill" className="shrink-0 text-[#F59E0B]" />
                    ) : (
                      <XCircle size={15} weight="fill" className="shrink-0 text-[#EF4444]" />
                    )}
                  </div>
                  <div
                    className={`mt-2 font-mono text-xs font-semibold tabular-nums ${
                      card.state === "ok"
                        ? "text-[#22C55E]"
                        : card.state === "warn"
                          ? "text-[#F59E0B]"
                          : "text-[#EF4444]"
                    }`}
                  >
                    {card.status}
                  </div>
                  <div className="mt-1 truncate font-mono text-[10px] text-[#64748B]" title={card.detail}>
                    {card.detail}
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* Detected ADB Devices */}
          <section className="rounded-[6px] border border-[#232933] bg-[#111419]">
            <div className="flex items-center justify-between border-b border-[#232933] px-4 py-3">
              <div className="flex items-center gap-2">
                <DeviceMobile size={15} weight="duotone" className="text-[#38BDF8]" />
                <h2 className="text-sm font-semibold text-[#F1F5F9]">Detected ADB Devices</h2>
              </div>
              <span className="font-mono text-[10px] tabular-nums text-[#94A3B8]">
                {adb?.devices?.length ?? 0} CONNECTED
              </span>
            </div>

            <div className="p-4">
              {adb?.devices && adb.devices.length > 0 ? (
                <div className="space-y-2">
                  {adb.devices.map((raw, idx) => {
                    const dev = formatDeviceEntry(raw);
                    const isPrimary = dev.serial === adb.serial;
                    return (
                      <div
                        key={`${dev.serial}-${idx}`}
                        className={`flex items-center justify-between rounded-[4px] border px-3 py-2.5 ${
                          isPrimary
                            ? "border-[#22C55E]/35 bg-[#22C55E]/6"
                            : "border-[#232933] bg-[#0B0D10]"
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="truncate font-mono text-xs font-semibold text-[#F1F5F9]">
                              {dev.serial}
                            </span>
                            {isPrimary && (
                              <span className="rounded-[2px] border border-[#22C55E]/35 bg-[#22C55E]/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[#22C55E]">
                                ACTIVE
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 font-mono text-[10px] text-[#94A3B8]">
                            {dev.meta}
                          </div>
                        </div>

                        {isPrimary && adb.width && adb.height && (
                          <div className="text-right font-mono text-[11px] tabular-nums">
                            <div className="text-[#F1F5F9]">
                              {adb.width}x{adb.height}
                            </div>
                            <div
                              className={
                                adb.status === "ready" ? "text-[#22C55E]" : "text-[#F59E0B]"
                              }
                            >
                              {(adb.orientation || adb.status).toUpperCase()}
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="rounded-[4px] border border-[#232933] bg-[#0B0D10] px-4 py-6 text-center">
                  <div className="text-xs font-medium text-[#94A3B8]">
                    No ADB devices detected
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-[#64748B]">
                    {adb?.error || "Connect Android phone with USB Debugging enabled and click Re-scan."}
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
