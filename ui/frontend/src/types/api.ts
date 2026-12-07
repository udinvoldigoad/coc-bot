export type BotMode = "builder" | "home";

export type NavTab = "command" | "history" | "memory" | "settings";

export interface HealthResponse {
  ok: boolean;
  version: string;
  repo_root: string;
}

export type AdbStatusValue = "ready" | "portrait" | "disconnected" | "adb_missing";

export interface AdbDeviceEntry {
  serial?: string;
  state?: string;
  model?: string;
}

export interface AdbPreflight {
  status: AdbStatusValue;
  serial: string | null;
  width: number | null;
  height: number | null;
  orientation: string | null;
  devices: Array<string | AdbDeviceEntry>;
  error: string | null;
}

export interface LlmPreflight {
  online: boolean;
  base_url: string;
  model: string;
  latency_ms: number | null;
  models_count: number;
  error: string | null;
}

export interface CalibrationPreflight {
  hv_ui: boolean;
  bb_ui: boolean;
  bb_swap: boolean;
  bb_swap_targets: number;
  bb_buildings_count: number;
  hv_buildings_count: number;
  uiautomator2_installed: boolean;
  notification_guard: boolean;
}

export interface PreflightResponse {
  adb: AdbPreflight;
  llm: LlmPreflight;
  calibration: CalibrationPreflight;
}

export interface RunStartRequest {
  mode: BotMode;
  live: boolean;
  live_confirm?: string;
  loop: boolean;
  auto_nav: boolean;
  debug_out?: string;
  serial?: string;
  min_gold?: number;
  min_elixir?: number;
  min_de?: number;
  max_skips?: number;
  bb_max_stage?: number;
  bb_fast_deploy?: boolean;
  no_memory?: boolean;
  memory_file?: string;
}

export interface RunStatus {
  running: boolean;
  pid: number | null;
  state: string;
  mode: BotMode | string | null;
  live: boolean;
  started_at: string | null;
  debug_out: string | null;
  latest_overlay: string | null;
  latest_cycle_json: string | null;
  banner_detected: boolean;
  last_swap_summary: string | null;
  exit_code: number | null;
  config: Partial<RunStartRequest> | Record<string, unknown> | null;
}

export interface LogEntry {
  ts: string;
  level: string;
  message: string;
}

export interface RunLogsResponse {
  logs: LogEntry[];
}

export type WsMessage =
  | {
      type: "snapshot";
      status: RunStatus;
      logs: LogEntry[];
    }
  | {
      type: "log";
      entry: LogEntry;
    }
  | {
      type: "state";
      state: string;
      banner_detected?: boolean;
      last_swap_summary?: string | null;
      status?: RunStatus;
    }
  | {
      type: "overlay";
      path?: string | null;
      path_rel?: string | null;
      latest_overlay?: string | null;
      latest_cycle_json?: string | null;
      status?: RunStatus;
    }
  | {
      type: "cycle_json";
      path?: string | null;
      path_rel?: string | null;
      latest_overlay?: string | null;
      latest_cycle_json?: string | null;
      status?: RunStatus;
    }
  | {
      type: "exit";
      exit_code: number | null;
      status?: RunStatus;
    }
  | {
      type: "ping" | "pong";
    };

export interface HistoryKpis {
  total_matches: number;
  win_rate: number;
  avg_destruction_pct: number;
  avg_time_to_first_action_s: number;
  auto_swaps_executed: number;
  llm_rate_pct: number;
  hv_count: number;
  bb_count: number;
}

export interface HistoryItem {
  id: string;
  session: string;
  mode: string;
  timestamp: string;
  status: string;
  stars: number | null;
  destruction_pct: number | null;
  stages_played: number | null;
  time_to_first_action_s: number | null;
  total_s: number | null;
  llm_used: boolean;
  fallback_reason: string | null;
  swaps_executed: boolean;
  swaps_count: number;
  banner_detected: boolean;
  overlay_path: string | null;
  json_path: string | null;
}

export interface HistorySessionSummary {
  name: string;
  hv_count?: number;
  bb_count?: number;
  last_timestamp?: string;
}

export interface HistoryResponse {
  sessions: Array<string | HistorySessionSummary>;
  kpis: HistoryKpis;
  items: HistoryItem[];
  total_items?: number;
}

export type MemoryVerdict = "PROVEN" | "MIXED" | "AVOID";

export interface MemoryEpisode {
  id?: string;
  timestamp?: string;
  mode?: string;
  verdict?: MemoryVerdict | string;
  score?: number;
  stars?: number | null;
  destruction_pct?: number | null;
  spread_style?: string;
  style?: string;
  entry_sides?: string[];
  entry_side?: string;
  side?: string;
  army_signature?: string;
  army_units?: string[];
  army?: string[] | Record<string, number> | string;
  units?: string[];
  lesson?: string;
  notes?: string;
  [key: string]: unknown;
}

export interface MemoryResponse {
  summary_text: string;
  total: number;
  win_rate: number;
  avg_score: number;
  best_style: string | null;
  best_side: string | null;
  episodes: MemoryEpisode[];
}

export interface RecalibrateResponse {
  changed: number;
  total: number;
}

export interface ConfigResponse {
  llm_base_url: string;
  llm_model: string;
  api_key_masked: string;
  api_key_set: boolean;
  llm_timeout_s: number | string;
  llm_timeout_s_num?: number;
  llm_reasoning_effort: string;
  cocbot_min_gold?: string | number;
  cocbot_min_elixir?: string | number;
  cocbot_min_dark_elixir?: string | number;
  cocbot_max_skips?: string | number;
  min_gold: number;
  min_elixir: number;
  min_dark_elixir: number;
  max_skips: number;
  defaults?: {
    cocbot_min_gold?: number;
    cocbot_min_elixir?: number;
    cocbot_min_dark_elixir?: number;
    cocbot_max_skips?: number;
  };
}

export interface ConfigUpdateRequest {
  llm_base_url?: string;
  llm_model?: string;
  llm_api_key?: string;
  llm_timeout_s?: number | string;
  llm_reasoning_effort?: string;
  cocbot_min_gold?: number | string;
  cocbot_min_elixir?: number | string;
  cocbot_min_dark_elixir?: number | string;
  cocbot_max_skips?: number | string;
  min_gold?: number | string;
  min_elixir?: number | string;
  min_dark_elixir?: number | string;
  max_skips?: number | string;
}

export interface TestLlmRequest {
  base_url?: string;
  model?: string;
  api_key?: string;
  llm_base_url?: string;
  llm_model?: string;
  llm_api_key?: string;
}

export interface TestLlmResponse {
  online: boolean;
  latency_ms: number | null;
  models: string[];
  error: string | null;
}

export interface ToastItem {
  id: string;
  tone: "success" | "warning" | "error" | "info";
  title: string;
  detail?: string;
}
