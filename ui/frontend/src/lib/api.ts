import type {
  ConfigResponse,
  ConfigUpdateRequest,
  HealthResponse,
  HistoryResponse,
  MemoryResponse,
  PreflightResponse,
  RecalibrateResponse,
  RunLogsResponse,
  RunStartRequest,
  RunStatus,
  TestLlmRequest,
  TestLlmResponse,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail || `Request failed (${status})`);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const payload = (await res.json()) as { detail?: string; error?: string; message?: string };
      detail = payload.detail || payload.error || payload.message || detail;
    } catch {
      try {
        const text = await res.text();
        if (text) detail = text;
      } catch {
        // ignore secondary parse errors
      }
    }
    throw new ApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),

  getPreflight: () => requestJson<PreflightResponse>("/api/preflight"),

  getRunStatus: () => requestJson<RunStatus>("/api/run/status"),

  startRun: (body: RunStartRequest) =>
    requestJson<RunStatus>("/api/run/start", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  stopRun: () =>
    requestJson<RunStatus>("/api/run/stop", {
      method: "POST",
    }),

  getRunLogs: (limit = 300) => requestJson<RunLogsResponse>(`/api/run/logs?limit=${limit}`),

  getHistory: (params: { session?: string; mode?: string; limit?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.session) qs.set("session", params.session);
    if (params.mode) qs.set("mode", params.mode);
    qs.set("limit", String(params.limit ?? 100));
    return requestJson<HistoryResponse>(`/api/history?${qs.toString()}`);
  },

  getHistoryDetail: async (path: string): Promise<Record<string, unknown>> => {
    const res = await requestJson<Record<string, unknown>>(
      `/api/history/detail?path=${encodeURIComponent(path)}`,
    );
    if (res && typeof res.data === "object" && res.data !== null && !Array.isArray(res.data)) {
      return res.data as Record<string, unknown>;
    }
    return res;
  },

  getDebugImageUrl: (path: string, cacheBuster?: number) => {
    const qs = new URLSearchParams({ path });
    if (cacheBuster !== undefined) qs.set("_t", String(cacheBuster));
    return `/api/debug-out/image?${qs.toString()}`;
  },

  fetchScreenshotBlob: async (force = false): Promise<{ url: string; capturedAt: number }> => {
    const qs = new URLSearchParams({
      force: force ? "true" : "false",
      _t: String(Date.now()),
    });
    const res = await fetch(`/api/device/screenshot?${qs.toString()}`);
    if (!res.ok) {
      let detail = `Device mirror unavailable (${res.status})`;
      try {
        const payload = (await res.json()) as { detail?: string; error?: string };
        detail = payload.detail || payload.error || detail;
      } catch {
        // ignore
      }
      throw new ApiError(res.status, detail);
    }
    const blob = await res.blob();
    return {
      url: URL.createObjectURL(blob),
      capturedAt: Date.now(),
    };
  },

  getMemory: (params: { mode?: string; verdict?: string } = {}) => {
    const qs = new URLSearchParams();
    if (params.mode) qs.set("mode", params.mode);
    if (params.verdict) qs.set("verdict", params.verdict);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<MemoryResponse>(`/api/memory${suffix}`);
  },

  recalibrateMemory: () =>
    requestJson<RecalibrateResponse>("/api/memory/recalibrate", {
      method: "POST",
    }),

  resetMemory: (confirm: string) =>
    requestJson<{ ok?: boolean; reset?: boolean }>("/api/memory/reset", {
      method: "POST",
      body: JSON.stringify({ confirm }),
    }),

  getConfig: () => requestJson<ConfigResponse>("/api/config"),

  updateConfig: async (body: ConfigUpdateRequest): Promise<ConfigResponse> => {
    const res = await requestJson<ConfigResponse | { ok?: boolean; changed?: string[]; config: ConfigResponse }>(
      "/api/config",
      {
        method: "PUT",
        body: JSON.stringify(body),
      },
    );
    if (res && "config" in res && res.config && typeof res.config === "object") {
      return res.config;
    }
    return res as ConfigResponse;
  },

  testLlm: (body: TestLlmRequest) =>
    requestJson<TestLlmResponse>("/api/config/test-llm", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};
