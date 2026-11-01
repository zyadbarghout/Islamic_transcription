import type { LiveEvent } from "./types";

interface ValidationIssue {
  loc?: unknown;
  msg?: unknown;
  message?: unknown;
}

export function readableApiError(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) return detail.trim();
  if (Array.isArray(detail)) {
    const issues = detail
      .map((entry) => {
        if (!entry || typeof entry !== "object") return String(entry ?? "").trim();
        const issue = entry as ValidationIssue;
        const location = Array.isArray(issue.loc)
          ? issue.loc
              .filter((part) => part !== "body")
              .map(String)
              .join(".")
          : "";
        const message = String(issue.msg ?? issue.message ?? "").trim();
        return [location, message].filter(Boolean).join(": ");
      })
      .filter(Boolean);
    if (issues.length) return issues.join(" · ");
  }
  if (detail && typeof detail === "object") {
    const issue = detail as ValidationIssue;
    const message = String(issue.msg ?? issue.message ?? "").trim();
    if (message) return message;
  }
  return fallback;
}

function cookie(name: string): string | undefined {
  return document.cookie
    .split("; ")
    .find((entry) => entry.startsWith(`${name}=`))
    ?.split("=")
    .slice(1)
    .join("=");
}

export async function api<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const csrf = cookie("iltp_csrf");
  if (csrf && !["GET", "HEAD"].includes(init.method ?? "GET")) {
    headers.set("X-CSRF-Token", decodeURIComponent(csrf));
  }
  const response = await fetch(path, {
    ...init,
    headers,
    credentials: "same-origin",
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: unknown };
      detail = readableApiError(payload.detail, detail);
    } catch {
      // Keep the HTTP status.
    }
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function websocketUrl(path: string): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const host =
    window.location.port === "5173"
      ? `${window.location.hostname}:8000`
      : window.location.host;
  return `${protocol}//${host}${path}`;
}

export interface EventConnection {
  close: () => void;
  lastSeq: () => number;
}

export function connectEvents(
  sessionId: string,
  role: "moderator" | "audience" | "output",
  token: string | null,
  onEvent: (event: LiveEvent) => void,
  onConnection: (connected: boolean) => void,
  onTerminalError?: (message: string) => void,
): EventConnection {
  let closed = false;
  let socket: WebSocket | null = null;
  let afterSeq = 0;
  let retry = 500;
  let reconnectTimer = 0;

  const connect = () => {
    if (closed) return;
    const query = new URLSearchParams({
      role,
      after_seq: String(afterSeq),
    });
    if (token) query.set("token", token);
    socket = new WebSocket(
      websocketUrl(`/api/v2/sessions/${sessionId}/events?${query}`),
    );
    socket.onopen = () => {
      retry = 500;
      onConnection(true);
    };
    socket.onmessage = (message) => {
      const event = JSON.parse(message.data as string) as LiveEvent;
      if (event.type === "heartbeat" || event.type === "stream.resync") return;
      if (event.type === "stream.snapshot") {
        afterSeq = Number(event.payload.reset_seq ?? event.seq);
        onEvent(event);
        return;
      }
      if (event.seq <= afterSeq) return;
      afterSeq = event.seq;
      onEvent(event);
    };
    socket.onerror = () => socket?.close();
    socket.onclose = (event) => {
      onConnection(false);
      if (event.code === 4401 || event.code === 4404) {
        closed = true;
        onTerminalError?.(
          event.code === 4404
            ? "This live session no longer exists."
            : "This caption link is invalid or expired. Scan the current QR code shown by the moderator.",
        );
        return;
      }
      if (!closed) {
        reconnectTimer = window.setTimeout(connect, retry + Math.random() * 300);
        retry = Math.min(10_000, retry * 1.7);
      }
    };
  };
  connect();
  return {
    close: () => {
      closed = true;
      window.clearTimeout(reconnectTimer);
      socket?.close();
    },
    lastSeq: () => afterSeq,
  };
}
