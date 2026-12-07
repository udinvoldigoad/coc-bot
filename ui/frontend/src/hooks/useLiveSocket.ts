import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import type { LogEntry, RunStatus, WsMessage } from "../types/api";

export type WsConnectionState = "connected" | "connecting" | "reconnecting" | "disconnected";

const DEFAULT_STATUS: RunStatus = {
  running: false,
  pid: null,
  state: "IDLE",
  mode: null,
  live: false,
  started_at: null,
  debug_out: null,
  latest_overlay: null,
  latest_cycle_json: null,
  banner_detected: false,
  last_swap_summary: null,
  exit_code: null,
  config: null,
};

const MAX_LOG_BUFFER = 600;

function normalizeRelPath(path: string | null | undefined): string | null {
  if (!path) return null;
  return path.replace(/\\/g, "/");
}

function normalizeStatusPaths(st: RunStatus): RunStatus {
  return {
    ...st,
    latest_overlay: normalizeRelPath(st.latest_overlay),
    latest_cycle_json: normalizeRelPath(st.latest_cycle_json),
  };
}

export function useLiveSocket(onRunFinished?: () => void) {
  const [status, setStatus] = useState<RunStatus>(DEFAULT_STATUS);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [wsState, setWsState] = useState<WsConnectionState>("connecting");
  const [overlayVersion, setOverlayVersion] = useState<number>(Date.now());

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const backoffRef = useRef<number>(1000);
  const unmountedRef = useRef<boolean>(false);
  const onRunFinishedRef = useRef(onRunFinished);
  onRunFinishedRef.current = onRunFinished;

  const refreshFromRest = useCallback(async () => {
    try {
      const [st, lg] = await Promise.all([api.getRunStatus(), api.getRunLogs(300)]);
      if (!unmountedRef.current) {
        setStatus((prev) => {
          const normalized = normalizeStatusPaths(st);
          if (normalized.latest_overlay && normalized.latest_overlay !== prev.latest_overlay) {
            setOverlayVersion(Date.now());
          }
          return normalized;
        });
        if (Array.isArray(lg.logs)) {
          setLogs(lg.logs.slice(-MAX_LOG_BUFFER));
        }
      }
    } catch {
      // Backend might be offline; keep last state cleanly
    }
  }, []);

  const clearLogs = useCallback(() => {
    setLogs([]);
  }, []);

  const updateStatusLocal = useCallback((next: RunStatus) => {
    const normalized = normalizeStatusPaths(next);
    setStatus(normalized);
    if (normalized.latest_overlay) {
      setOverlayVersion(Date.now());
    }
  }, []);

  useEffect(() => {
    unmountedRef.current = false;

    const connect = () => {
      if (unmountedRef.current) return;
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${protocol}//${window.location.host}/ws/live`;

      setWsState((prev) => (prev === "connected" ? "connected" : "connecting"));

      try {
        const ws = new WebSocket(url);
        wsRef.current = ws;

        ws.onopen = () => {
          if (unmountedRef.current) return;
          backoffRef.current = 1000;
          setWsState("connected");
        };

        ws.onmessage = (event) => {
          if (unmountedRef.current) return;
          try {
            const msg = JSON.parse(event.data as string) as WsMessage;
            switch (msg.type) {
              case "snapshot":
                if (msg.status) {
                  const normalized = normalizeStatusPaths(msg.status);
                  setStatus(normalized);
                  if (normalized.latest_overlay) {
                    setOverlayVersion(Date.now());
                  }
                }
                if (Array.isArray(msg.logs)) {
                  setLogs(msg.logs.slice(-MAX_LOG_BUFFER));
                }
                break;
              case "log":
                if (msg.entry) {
                  setLogs((prev) => {
                    const next = [...prev, msg.entry];
                    return next.length > MAX_LOG_BUFFER
                      ? next.slice(next.length - MAX_LOG_BUFFER)
                      : next;
                  });
                }
                break;
              case "state":
                setStatus((prev) => {
                  const merged: RunStatus = {
                    ...prev,
                    ...(msg.status ? normalizeStatusPaths(msg.status) : {}),
                    state: msg.state ?? msg.status?.state ?? prev.state,
                    banner_detected:
                      msg.banner_detected ??
                      msg.status?.banner_detected ??
                      prev.banner_detected,
                    last_swap_summary:
                      msg.last_swap_summary !== undefined
                        ? msg.last_swap_summary
                        : (msg.status?.last_swap_summary ?? prev.last_swap_summary),
                  };
                  return merged;
                });
                break;
              case "overlay": {
                const nextOverlay = normalizeRelPath(
                  msg.latest_overlay ?? msg.path_rel ?? msg.path ?? msg.status?.latest_overlay,
                );
                const nextCycle = normalizeRelPath(
                  msg.latest_cycle_json ?? msg.status?.latest_cycle_json,
                );
                setStatus((prev) => ({
                  ...prev,
                  ...(msg.status ? normalizeStatusPaths(msg.status) : {}),
                  latest_overlay: nextOverlay ?? prev.latest_overlay,
                  latest_cycle_json: nextCycle ?? prev.latest_cycle_json,
                }));
                setOverlayVersion(Date.now());
                break;
              }
              case "cycle_json": {
                const nextCycle = normalizeRelPath(
                  msg.latest_cycle_json ?? msg.path_rel ?? msg.path ?? msg.status?.latest_cycle_json,
                );
                setStatus((prev) => ({
                  ...prev,
                  ...(msg.status ? normalizeStatusPaths(msg.status) : {}),
                  latest_cycle_json: nextCycle ?? prev.latest_cycle_json,
                }));
                break;
              }
              case "exit":
                setStatus((prev) => ({
                  ...prev,
                  ...(msg.status ? normalizeStatusPaths(msg.status) : {}),
                  running: false,
                  exit_code: msg.exit_code ?? msg.status?.exit_code ?? prev.exit_code,
                }));
                onRunFinishedRef.current?.();
                break;
              case "ping":
              case "pong":
                break;
            }
          } catch {
            // Ignore malformed messages
          }
        };

        ws.onerror = () => {
          // Will trigger onclose
        };

        ws.onclose = () => {
          if (unmountedRef.current) return;
          wsRef.current = null;
          setWsState("reconnecting");
          const waitMs = backoffRef.current;
          backoffRef.current = Math.min(15000, Math.round(backoffRef.current * 1.8));
          reconnectTimerRef.current = window.setTimeout(connect, waitMs);
        };
      } catch {
        setWsState("disconnected");
        const waitMs = backoffRef.current;
        backoffRef.current = Math.min(15000, Math.round(backoffRef.current * 1.8));
        reconnectTimerRef.current = window.setTimeout(connect, waitMs);
      }
    };

    // Initial REST bootstrap + WebSocket stream
    void refreshFromRest();
    connect();

    return () => {
      unmountedRef.current = true;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [refreshFromRest]);

  // Lightweight fallback REST polling only when WS is not connected
  useEffect(() => {
    if (wsState === "connected") return;
    const id = window.setInterval(() => {
      void refreshFromRest();
    }, 5000);
    return () => window.clearInterval(id);
  }, [wsState, refreshFromRest]);

  return {
    status,
    logs,
    wsState,
    overlayVersion,
    clearLogs,
    refreshFromRest,
    updateStatusLocal,
  };
}
