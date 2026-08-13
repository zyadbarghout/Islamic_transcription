import { FormEvent, useEffect, useMemo, useReducer, useRef, useState } from "react";
import QRCode from "qrcode";
import { api, connectEvents, type EventConnection } from "./api";
import {
  CaptureInUseError,
  listAudioInputs,
  startAudioCapture,
  startInputMonitor,
  type AudioTelemetry,
  type LiveAudioCapture,
} from "./audio";
import {
  LanguageSwitcher,
  translateRuntimeText,
  useI18n,
} from "./i18n";
import { SegmentCard } from "./SegmentCard";
import {
  emptyLiveTranscript,
  liveTranscriptReducer,
  reconciledLiveStableText,
  type LiveTranscriptState,
} from "./liveTranscript";
import {
  compareSpeechOrder,
  LIVE_CAPTION_TAB_ID,
  resolveReviewSelection,
} from "./reviewQueue";
import {
  Icon,
  StudioDrawer,
  StudioHeader,
  type StudioView,
} from "./StudioShell";
import type {
  AsrEngine,
  InputProfile,
  LiveEvent,
  LiveMode,
  LiveSegment,
  LiveSession,
  Readiness,
  ReviewPolicy,
  TargetLocale,
} from "./types";

interface PipelineIssue {
  component: string;
  message: string;
  occurredAt: string;
  persistent: boolean;
}

interface SetupState {
  title: string;
  speaker: string;
  mode: LiveMode;
  asr_engine: AsrEngine;
  input_profile: InputProfile;
  review_policy: ReviewPolicy;
  auto_publish_delay_seconds: number;
  target_locales: TargetLocale[];
  phrase_hints: string;
}

const initialSetup: SetupState = {
  title: "Friday Khutbah",
  speaker: "Imam",
  mode: "local_only",
  asr_engine: "adaptive",
  input_profile: "line",
  review_policy: "fast_safe_auto",
  auto_publish_delay_seconds: 5,
  target_locales: ["en", "de"],
  phrase_hints: "",
};

interface UnifiedArabicFlowProps {
  listening: boolean;
  transcript: LiveTranscriptState;
}

function UnifiedArabicFlow({
  listening,
  transcript,
}: UnifiedArabicFlowProps) {
  const { t } = useI18n();
  const stableLiveText = reconciledLiveStableText(transcript);
  const hasLiveWords = Boolean(stableLiveText);

  return (
    <div
      className={`unified-arabic-flow ${hasLiveWords ? "has-continuation" : ""}`}
      data-testid="unified-arabic-flow"
    >
      <div
        aria-live="polite"
        className="unified-arabic-flow__live"
        dir="rtl"
        lang="ar"
      >
        {stableLiveText && (
          <span className="live-transcript-finalized">{stableLiveText}</span>
        )}
        {!hasLiveWords &&
          (listening ? (
            <span className="unified-arabic-flow__waiting">
              في انتظار الكلام…
            </span>
          ) : (
            <span className="unified-arabic-flow__waiting" dir="auto">
              <strong>{t("Review queue clear")}</strong>
              <small>{t("Start capture when the speaker is ready.")}</small>
            </span>
          ))}
      </div>
    </div>
  );
}

interface CaptionTabsProps {
  includeLive: boolean;
  listening: boolean;
  segments: LiveSegment[];
  selectedId: string | null;
  onSelect: (segmentId: string) => void;
}

function CaptionTabs({
  includeLive,
  listening,
  segments,
  selectedId,
  onSelect,
}: CaptionTabsProps) {
  const { t } = useI18n();
  if (segments.length === 0 && !includeLive) return null;
  return (
    <nav className="compact-queue caption-tabs" aria-label={t("Caption queue")}>
      <div role="tablist" aria-orientation="horizontal">
        {segments.map((segment, index) => (
          <button
            aria-selected={segment.id === selectedId}
            className={segment.id === selectedId ? "is-selected" : ""}
            key={segment.id}
            onClick={() => onSelect(segment.id)}
            role="tab"
            type="button"
          >
            <b>{index + 1}</b>
            <span dir="rtl" lang="ar">{segment.arabic_text}</span>
            <small>
              {segment.stage === "auto_pending"
                ? t("Auto-publish pending")
                : segment.stage === "review_required"
                  ? t("review required")
                  : t("Waiting in order")}
            </small>
          </button>
        ))}
        {includeLive && (
          <button
            aria-selected={selectedId === LIVE_CAPTION_TAB_ID}
            className={`caption-tabs__live ${
              selectedId === LIVE_CAPTION_TAB_ID ? "is-selected" : ""
            }`}
            onClick={() => onSelect(LIVE_CAPTION_TAB_ID)}
            role="tab"
            type="button"
          >
            <span className="caption-tabs__live-dot" aria-hidden="true" />
            <span>{t("Live speech")}</span>
            <small>{listening ? t("Listening") : t("Ready")}</small>
          </button>
        )}
      </div>
    </nav>
  );
}

function upsert(segments: LiveSegment[], incoming: LiveSegment): LiveSegment[] {
  const existing = segments.findIndex((segment) => segment.id === incoming.id);
  if (existing < 0) return [...segments, incoming];
  if (segments[existing].revision > incoming.revision) return segments;
  const next = [...segments];
  next[existing] = incoming;
  return next;
}

export function ModeratorApp() {
  const { language: uiLanguage, t } = useI18n();
  const [authEnabled, setAuthEnabled] = useState(false);
  const [authenticated, setAuthenticated] = useState(false);
  const [password, setPassword] = useState("");
  const [readiness, setReadiness] = useState<Readiness | null>(null);
  const [setup, setSetup] = useState(initialSetup);
  const [session, setSession] = useState<LiveSession | null>(null);
  const [sessionModelsReady, setSessionModelsReady] = useState(false);
  const [segments, setSegments] = useState<LiveSegment[]>([]);
  const [liveTranscript, dispatchLiveTranscript] = useReducer(
    liveTranscriptReducer,
    emptyLiveTranscript,
  );
  const [pipelineState, setPipelineState] = useState("Preflight");
  const [pipelineIssues, setPipelineIssues] = useState<
    Record<string, PipelineIssue>
  >({});
  const [connected, setConnected] = useState(false);
  const [listening, setListening] = useState(false);
  const [testingInput, setTestingInput] = useState(false);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [telemetry, setTelemetry] = useState<AudioTelemetry>({
    rms: 0,
    peak: 0,
    acknowledgedSeq: 0,
    bufferedSeconds: 0,
  });
  const [qrCode, setQrCode] = useState("");
  const [phoneQrCode, setPhoneQrCode] = useState("");
  const [certificateQrCode, setCertificateQrCode] = useState("");
  const [fallbackText, setFallbackText] = useState("");
  const [activeView, setActiveView] = useState<StudioView>("studio");
  const [advancedEnabled, setAdvancedEnabled] = useState(false);
  const [audienceDrawerOpen, setAudienceDrawerOpen] = useState(false);
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(null);
  const reviewerChoseTab = useRef(false);
  const [moderatorRevisions, setModeratorRevisions] = useState<
    Record<string, number>
  >({});
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [captureConflict, setCaptureConflict] = useState<{
    owner: string;
  } | null>(null);
  const [endedUndoUntil, setEndedUndoUntil] = useState<number | null>(null);
  const eventConnection = useRef<EventConnection | null>(null);
  const capture = useRef<LiveAudioCapture | null>(null);
  const inputMonitor = useRef<LiveAudioCapture | null>(null);
  const captureId = useRef(crypto.randomUUID());
  const captureLabel = useRef(
    /iPhone|iPad|Android|Mobile/i.test(navigator.userAgent)
      ? "Phone moderator"
      : "Studio moderator",
  );

  const pendingQueue = useMemo(
    () =>
      segments
        // The developing semantic unit belongs only to the live-speech tab.
        // It becomes a review tab once its Arabic boundary is complete, even
        // while translation/reference enrichment is still preparing.
        .filter(
          (segment) => !segment.published && segment.stage !== "assembling",
        )
        .sort(compareSpeechOrder),
    [segments],
  );
  const published = useMemo(
    () =>
      segments
        .filter((segment) => segment.published)
        .sort(compareSpeechOrder),
    [segments],
  );
  const liveTabAvailable = Boolean(session && session.status !== "ended");
  const liveTabSelected = selectedSegmentId === LIVE_CAPTION_TAB_ID;
  const selectedPending = liveTabSelected
    ? null
    : pendingQueue.find((segment) => segment.id === selectedSegmentId) ??
      pendingQueue[0] ??
      null;
  const audienceUrl = useMemo(() => {
    if (!session?.audience_token) return "";
    const url = new URL(
      "/audience",
      readiness?.relay.lan_url || window.location.origin,
    );
    url.searchParams.set("session", session.id);
    url.searchParams.set("token", session.audience_token);
    return url.toString();
  }, [readiness?.relay.lan_url, session]);
  const phoneStudioUrl = readiness?.relay.secure_lan_url ?? "";
  const certificateUrl = readiness?.relay.ca_profile_url ?? "";
  const selectedAsrLabel =
    session?.selected_asr === "unavailable"
      ? t("Not configured")
      : session?.asr_engine === "adaptive"
        ? t("Verified")
        : session?.asr_engine === "nemotron"
          ? t("Fast local")
          : session?.asr_engine === "cohere_arabic"
            ? t("Legacy accuracy mode")
            : t("Legacy Whisper mode");

  useEffect(() => {
    const resolved = resolveReviewSelection(
      selectedSegmentId,
      pendingQueue.map((segment) => segment.id),
      liveTabAvailable,
      reviewerChoseTab.current,
    );
    if (resolved === selectedSegmentId) return;
    reviewerChoseTab.current = resolved === LIVE_CAPTION_TAB_ID
      ? reviewerChoseTab.current
      : false;
    setSelectedSegmentId(resolved);
  }, [liveTabAvailable, pendingQueue, selectedSegmentId]);

  function selectCaptionTab(segmentId: string) {
    reviewerChoseTab.current = segmentId === LIVE_CAPTION_TAB_ID;
    setSelectedSegmentId(segmentId);
  }

  function removeCaptionFromReview(segmentId: string) {
    reviewerChoseTab.current = false;
    setSelectedSegmentId(null);
    setSegments((current) =>
      current.filter((item) => item.id !== segmentId),
    );
  }

  useEffect(() => {
    async function restoreSession() {
      const sessions = await api<LiveSession[]>("/api/v2/sessions");
      const candidate = sessions.find((item) => item.status !== "ended");
      if (!candidate) return;
      const [restored, restoredSegments] = await Promise.all([
        api<LiveSession>(`/api/v2/sessions/${candidate.id}`),
        api<LiveSegment[]>(`/api/v2/sessions/${candidate.id}/segments`),
      ]);
      setSession(restored);
      setSessionModelsReady(false);
      setSegments(restoredSegments);
      setActiveView("studio");
      setPipelineState(
        restored.status === "live" ? "Ready to resume capture" : "Ready to go live",
      );
      attachEvents(restored);
    }

    void Promise.all([
      api<{ authentication_enabled: boolean }>("/api/v2/auth/status"),
      api<Readiness>("/api/v2/health/ready"),
    ])
      .then(async ([auth, ready]) => {
        setAuthEnabled(auth.authentication_enabled);
        setReadiness(ready);
        setSetup((current) => ({
          ...current,
          // Balanced mode owns the explicit WhisperKit recovery path when the
          // Nemotron sidecar is still warming or unavailable. Do not silently
          // select a hidden legacy engine in the operator UI.
          asr_engine: "adaptive",
        }));
        if (!auth.authentication_enabled) {
          setAuthenticated(true);
          await restoreSession();
          return;
        }
        try {
          await restoreSession();
          setAuthenticated(true);
        } catch {
          setAuthenticated(false);
        }
      })
      .catch((caught) =>
        setError(caught instanceof Error ? caught.message : "Preflight failed"),
      );
    void listAudioInputs(false).then(setDevices).catch(() => undefined);
    return () => {
      eventConnection.current?.close();
      void capture.current?.stop();
      void inputMonitor.current?.stop();
    };
  }, []);

  useEffect(() => {
    if (
      readiness?.nemotron_asr?.available &&
      readiness.local_translation.available &&
      (setup.asr_engine !== "adaptive" || readiness.cohere_asr.available)
    ) {
      return;
    }
    let cancelled = false;
    const refresh = () => {
      void api<Readiness>("/api/v2/health/ready")
        .then((next) => {
          if (!cancelled) setReadiness(next);
        })
        .catch(() => undefined);
    };
    const timer = window.setInterval(refresh, 3_000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [
    readiness?.nemotron_asr?.available,
    readiness?.cohere_asr.available,
    readiness?.local_translation.available,
    setup.asr_engine,
  ]);

  useEffect(() => {
    if (!session || session.status === "ended") {
      setSessionModelsReady(false);
      return;
    }
    let cancelled = false;
    let timer: number | undefined;
    const check = () => {
      void api<{ ready: boolean; state: string }>(
        `/api/v2/sessions/${session.id}/preflight`,
      )
        .then((result) => {
          if (cancelled) return;
          setSessionModelsReady(result.ready);
          if (result.ready) {
            setPipelineState((current) =>
              current === "Starting services" ? "Ready to go live" : current,
            );
          } else {
            setPipelineState("Starting services");
            timer = window.setTimeout(check, 2_000);
          }
        })
        .catch(() => {
          if (!cancelled) timer = window.setTimeout(check, 2_000);
        });
    };
    check();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [session?.id, session?.status]);

  useEffect(() => {
    if (!audienceUrl) {
      setQrCode("");
      return;
    }
    void QRCode.toDataURL(audienceUrl, {
      margin: 1,
      width: 220,
      color: { dark: "#071714", light: "#f7f4ea" },
    }).then(setQrCode);
  }, [audienceUrl]);

  useEffect(() => {
    if (!phoneStudioUrl) {
      setPhoneQrCode("");
      return;
    }
    void QRCode.toDataURL(phoneStudioUrl, {
      margin: 1,
      width: 220,
      color: { dark: "#071714", light: "#f7f4ea" },
    }).then(setPhoneQrCode);
  }, [phoneStudioUrl]);

  useEffect(() => {
    if (!certificateUrl) {
      setCertificateQrCode("");
      return;
    }
    void QRCode.toDataURL(certificateUrl, {
      margin: 1,
      width: 220,
      color: { dark: "#071714", light: "#f7f4ea" },
    }).then(setCertificateQrCode);
  }, [certificateUrl]);

  useEffect(() => {
    if (!session || session.status === "ended") return;
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.tagName === "SELECT" ||
        target?.isContentEditable
      ) {
        return;
      }
      if (event.altKey && event.key.toLowerCase() === "l") {
        event.preventDefault();
        void toggleListening();
        return;
      }
      if (!pendingQueue.length || event.altKey || event.metaKey || event.ctrlKey) {
        return;
      }
      const currentIndex = Math.max(
        0,
        pendingQueue.findIndex((item) => item.id === selectedPending?.id),
      );
      if (event.key.toLowerCase() === "j") {
        event.preventDefault();
        setSelectedSegmentId(
          pendingQueue[Math.min(pendingQueue.length - 1, currentIndex + 1)].id,
        );
      } else if (event.key.toLowerCase() === "k") {
        event.preventDefault();
        setSelectedSegmentId(pendingQueue[Math.max(0, currentIndex - 1)].id);
      } else if (event.key.toLowerCase() === "n") {
        event.preventDefault();
        setSelectedSegmentId(pendingQueue[0].id);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [listening, pendingQueue, selectedPending?.id, session]);

  function handleEvent(event: LiveEvent) {
    if (event.type === "segments.discarded") {
      const discarded = Array.isArray(event.payload.segment_ids)
        ? event.payload.segment_ids.map(String)
        : [];
      setSegments((current) =>
        current.filter((segment) => !discarded.includes(segment.id)),
      );
      setSelectedSegmentId((current) => {
        if (!current || !discarded.includes(current)) return current;
        reviewerChoseTab.current = false;
        return null;
      });
      return;
    }
    if (event.type === "asr.partial") {
      dispatchLiveTranscript({
        type: "partial",
        utteranceId: String(event.payload.utterance_id || "legacy-active"),
        text: String(event.payload.text ?? ""),
        stableText: String(event.payload.stable_text ?? ""),
      });
      setPipelineState("Transcribing");
      return;
    }
    if (event.type === "pipeline.degraded" || event.type === "audio.gap") {
      const reason = String(event.payload.reason ?? "audio gap");
      const component =
        event.type === "audio.gap"
          ? "audio_gap"
          : String(event.payload.component ?? reason.split(":")[0]);
      setPipelineIssues((current) => ({
        ...current,
        [component]: {
          component,
          message: reason,
          occurredAt: event.occurred_at,
          persistent: event.type === "audio.gap",
        },
      }));
      setPipelineState(`Degraded · ${reason}`);
    } else if (event.type === "pipeline.recovered") {
      const component = String(event.payload.component ?? "");
      setPipelineIssues((current) => {
        const next = { ...current };
        delete next[component];
        return next;
      });
      setPipelineState("Live · recovered");
    } else if (event.type === "asr.final") {
      if (event.payload.segment) {
        dispatchLiveTranscript({
          type: "final",
          utteranceId: String(event.payload.utterance_id || "legacy-active"),
          segment: event.payload.segment,
          semanticPending: Boolean(event.payload.semantic_pending),
        });
      }
      setPipelineState(
        event.payload.semantic_pending
          ? "Listening for the rest of this thought"
          : "Preparing caption",
      );
    } else if (
      event.type === "semantic.ready" ||
      event.type === "semantic.unit_ready"
    ) {
      dispatchLiveTranscript({
        type: "semanticReady",
        segmentId: event.payload.segment?.id ?? event.segment_id ?? null,
      });
      setPipelineState("Preparing caption");
    } else if (
      event.type === "translation.started" ||
      event.type === "translation.retrying"
    ) {
      setPipelineState("Preparing caption");
    } else if (event.type === "translation.ready") {
      setPipelineState("Preparing caption");
    } else if (
      event.type === "translation.failed" ||
      event.type === "translation.draft_ready"
    ) {
      setPipelineState("Action needed");
    } else if (event.type === "translation.cancelled") {
      setPipelineState("Action needed");
    } else if (event.type === "segment.auto_publish_scheduled") {
      setPipelineState("Ready for review");
    } else if (event.type === "segment.auto_publish_held") {
      setPipelineState("Held for reviewer");
    } else if (event.type === "segment.queued") {
      setPipelineState("Waiting in order");
    } else if (
      event.type === "segment.revised" &&
      event.payload.segment &&
      Object.keys(event.payload.segment.translation_errors ?? {}).length === 0
    ) {
      setPipelineState("Ready for review");
    } else if (event.type === "segment.published") {
      setPipelineState("Live");
      const publishedId = String(
        event.payload.segment?.id ?? event.segment_id ?? "",
      );
      // Advance only when the caption currently in focus was published. An
      // update to another tab must never steal reviewer focus.
      setSelectedSegmentId((current) => {
        if (current !== publishedId) return current;
        reviewerChoseTab.current = false;
        return null;
      });
    } else if (
      event.type === "session.publication_settings_changed" &&
      event.payload.session
    ) {
      const updatedSession = event.payload.session as LiveSession;
      setSession((current) =>
        current
          ? { ...updatedSession, audience_token: current.audience_token }
          : updatedSession,
      );
    }
    const incoming = event.payload.segment;
    if (incoming) {
      if (event.type === "segment.revised") {
        setModeratorRevisions((current) => ({
          ...current,
          [incoming.id]: Math.max(
            current[incoming.id] ?? 0,
            incoming.revision,
          ),
        }));
      }
      const provisionalSemanticUnit =
        (event.type === "semantic.ready" ||
          event.type === "semantic.unit_ready") &&
        incoming.verification_status === "pending";
      // In Verified mode the semantic event contains the fast Nemotron draft.
      // Keep it in the continuous live field until Cohere resolves it instead
      // of opening a review tab that visibly rewrites itself moments later.
      // The verification event carries the first authoritative review text.
      if (!provisionalSemanticUnit) {
        setSegments((current) => upsert(current, incoming));
      }
      if (!incoming.published && incoming.stage === "review_required") {
        setActiveView("studio");
      }
    }
  }

  function captureStatus(message: string) {
    setPipelineState(message);
    if (message.startsWith("Audio reconnecting")) {
      setPipelineIssues((current) => ({
        ...current,
        capture_connection: {
          component: "capture_connection",
          message,
          occurredAt: new Date().toISOString(),
          persistent: false,
        },
      }));
    } else if (
      message.startsWith("Live · audio reconnected") ||
      message.startsWith("Live · microphone signal restored")
    ) {
      setPipelineIssues((current) => {
        const next = { ...current };
        delete next.capture_connection;
        delete next.microphone_signal;
        return next;
      });
    } else if (message.startsWith("No microphone signal")) {
      setPipelineIssues((current) => ({
        ...current,
        microphone_signal: {
          component: "microphone_signal",
          message,
          occurredAt: new Date().toISOString(),
          persistent: false,
        },
      }));
    }
  }

  function attachEvents(created: LiveSession) {
    eventConnection.current?.close();
    eventConnection.current = connectEvents(
      created.id,
      "moderator",
      null,
      handleEvent,
      setConnected,
    );
  }

  async function refreshInputs() {
    try {
      const inputs = await listAudioInputs(true);
      setDevices(inputs);
      if (!deviceId && inputs[0]) setDeviceId(inputs[0].deviceId);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Microphone permission failed");
    }
  }

  async function toggleInputTest() {
    if (testingInput) {
      await inputMonitor.current?.stop();
      inputMonitor.current = null;
      setTestingInput(false);
      setTelemetry({
        rms: 0,
        peak: 0,
        acknowledgedSeq: 0,
        bufferedSeconds: 0,
      });
      return;
    }
    try {
      const inputs = await listAudioInputs(true);
      setDevices(inputs);
      const selected = deviceId || inputs[0]?.deviceId || "";
      setDeviceId(selected);
      inputMonitor.current = await startInputMonitor(
        selected,
        setup.input_profile,
        setTelemetry,
      );
      setTestingInput(true);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Input test failed");
    }
  }

  async function logIn(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api("/api/v2/auth/login", {
        method: "POST",
        body: JSON.stringify({ password }),
      });
      setAuthenticated(true);
      setPassword("");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Sign in failed");
    } finally {
      setBusy(false);
    }
  }

  async function prepareSession(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await inputMonitor.current?.stop();
      inputMonitor.current = null;
      setTestingInput(false);
      const created = await api<LiveSession>("/api/v2/sessions", {
        method: "POST",
        body: JSON.stringify({
          title: setup.title,
          speaker: setup.speaker,
          mode: setup.mode,
          asr_engine: setup.asr_engine,
          source_locale: "ar-SA",
          target_locale: setup.target_locales[0],
          target_locales: setup.target_locales,
          input_profile: setup.input_profile,
          review_policy: setup.review_policy,
          auto_publish_delay_seconds: setup.auto_publish_delay_seconds,
          phrase_hints: setup.phrase_hints
            .split(/[،,]/)
            .map((phrase) => phrase.trim())
            .filter(Boolean),
        }),
      });
      setSession(created);
      setSessionModelsReady(false);
      setSegments([]);
      setActiveView("studio");
      setSelectedSegmentId(null);
      reviewerChoseTab.current = false;
      setPipelineState("Starting services");
      setPipelineIssues({});
      dispatchLiveTranscript({ type: "reset" });
      setCaptureConflict(null);
      attachEvents(created);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not prepare session");
    } finally {
      setBusy(false);
    }
  }

  async function beginListening(takeover = false) {
    if (!session) return;
    setError("");
    setBusy(true);
    try {
      const started = await api<LiveSession>(
        `/api/v2/sessions/${session.id}/start`,
        { method: "POST" },
      );
      setSession((current) => current ? { ...started, audience_token: current.audience_token } : started);
      capture.current = await startAudioCapture(
        session.id,
        deviceId,
        session.input_profile,
        setTelemetry,
        captureStatus,
        {
          id: captureId.current,
          label: captureLabel.current,
          takeover,
        },
      );
      void listAudioInputs(false).then(setDevices).catch(() => undefined);
      setListening(true);
      setCaptureConflict(null);
      setPipelineIssues((current) =>
        Object.fromEntries(
          Object.entries(current).filter(([, issue]) => issue.persistent),
        ),
      );
      setPipelineState("Live");
    } catch (caught) {
      if (caught instanceof CaptureInUseError) {
        setCaptureConflict({ owner: caught.owner });
        setError("");
      } else {
        setError(caught instanceof Error ? caught.message : "Could not start audio");
      }
    } finally {
      setBusy(false);
    }
  }

  async function toggleListening() {
    if (!session) return;
    if (listening) {
      await capture.current?.stop();
      capture.current = null;
      setListening(false);
      setPipelineState("Paused");
      return;
    }
    await beginListening(false);
  }

  async function endSession() {
    if (!session) return;
    if (
      !window.confirm(
        t("End this live session? You can reopen it briefly if this was accidental."),
      )
    ) {
      return;
    }
    setBusy(true);
    try {
      await capture.current?.stop();
      capture.current = null;
      setListening(false);
      const ended = await api<LiveSession>(
        `/api/v2/sessions/${session.id}/end`,
        { method: "POST" },
      );
      setSession((current) => current ? { ...ended, audience_token: current.audience_token } : ended);
      setPipelineState("Session ended");
      const undoUntil = Date.now() + 15_000;
      setEndedUndoUntil(undoUntil);
      window.setTimeout(
        () =>
          setEndedUndoUntil((current) =>
            current === undoUntil ? null : current,
          ),
        15_000,
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not end session");
    } finally {
      setBusy(false);
    }
  }

  async function reopenEndedSession() {
    if (!session || session.status !== "ended") return;
    setBusy(true);
    setError("");
    try {
      const reopened = await api<LiveSession>(
        `/api/v2/sessions/${session.id}/start`,
        { method: "POST" },
      );
      setSession((current) =>
        current
          ? { ...reopened, audience_token: current.audience_token }
          : reopened,
      );
      setEndedUndoUntil(null);
      setPipelineState("Ready to resume capture");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not reopen session");
    } finally {
      setBusy(false);
    }
  }

  async function deleteSession() {
    if (!session || session.status !== "ended") return;
    if (!window.confirm(t("Delete this transcript and its audit history from this Mac?"))) {
      return;
    }
    setBusy(true);
    try {
      await api(`/api/v2/sessions/${session.id}`, { method: "DELETE" });
      eventConnection.current?.close();
      setSession(null);
      setSegments([]);
      dispatchLiveTranscript({ type: "reset" });
      setActiveView("studio");
      setSelectedSegmentId(null);
      reviewerChoseTab.current = false;
      setPipelineState("Preflight");
      setPipelineIssues({});
      setCaptureConflict(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not delete session");
    } finally {
      setBusy(false);
    }
  }

  async function injectFallback(event: FormEvent) {
    event.preventDefault();
    if (!session || !fallbackText.trim()) return;
    setBusy(true);
    try {
      const created = await api<LiveSegment>(
        `/api/v2/sessions/${session.id}/segments`,
        {
          method: "POST",
          body: JSON.stringify({ text: fallbackText.trim(), confidence: null }),
        },
      );
      setSegments((current) => upsert(current, created));
      setFallbackText("");
      setActiveView("studio");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not add transcript");
    } finally {
      setBusy(false);
    }
  }

  async function updatePublicationDelay(delaySeconds: number) {
    if (!session) return;
    const normalized = Math.max(0, Math.min(60, Math.round(delaySeconds)));
    const previous = session.auto_publish_delay_seconds;
    setSession({ ...session, auto_publish_delay_seconds: normalized });
    try {
      const updated = await api<LiveSession>(
        `/api/v2/sessions/${session.id}/publication`,
        {
          method: "PATCH",
          body: JSON.stringify({ auto_publish_delay_seconds: normalized }),
        },
      );
      setSession((current) =>
        current
          ? { ...updated, audience_token: current.audience_token }
          : updated,
      );
    } catch (caught) {
      setSession((current) =>
        current
          ? { ...current, auto_publish_delay_seconds: previous }
          : current,
      );
      setError(
        caught instanceof Error
          ? caught.message
          : "Could not update publication delay",
      );
    }
  }

  const hasReviewReady = pendingQueue.some((segment) =>
    ["auto_pending", "queued", "review_required"].includes(segment.stage),
  );
  const headerStatus = session
    ? connected
      ? Object.keys(pipelineIssues).length > 0
        ? t("Action needed")
        : hasReviewReady
          ? t("Ready for review")
          : listening
            ? t("Listening")
            : translateRuntimeText(pipelineState, t)
      : t("Reconnecting")
    : readiness?.ready
      ? t("Ready")
      : readiness
        ? t("Action needed")
        : t("Starting services");
  const statusTone =
    Object.keys(pipelineIssues).length > 0 ||
    pipelineState.startsWith("Degraded") ||
    headerStatus === t("Action needed")
      ? "warning"
      : readiness?.ready || connected
        ? "ready"
        : "neutral";
  const latestPublished = published.at(-1);
  const liveHeaderControls =
    session && session.status !== "ended" ? (
      <div
        aria-label={t("Live audio controls")}
        className="header-live-controls"
        role="group"
      >
        <div className="toolbar-signal">
          <Icon name="audio" />
          <div>
            <span>{t("Input")}</span>
            <strong>
              {telemetry.peak > 0.98
                ? t("Clipping")
                : listening
                  ? t("Signal active")
                  : t("Paused")}
            </strong>
          </div>
          <div
            className="meter"
            aria-label={t("Audio peak {{percent}} percent", {
              percent: Math.round(telemetry.peak * 100),
            })}
          >
            <span
              style={{
                width: `${Math.min(100, telemetry.peak * 100)}%`,
              }}
            />
          </div>
        </div>
        <label className="toolbar-input">
          <span>{t("Audio input")}</span>
          <select
            value={deviceId}
            onChange={(event) => setDeviceId(event.target.value)}
          >
            <option value="">{t("System default")}</option>
            {devices.map((device, index) => (
              <option value={device.deviceId} key={device.deviceId}>
                {device.label ||
                  t("Audio input {{number}}", { number: index + 1 })}
              </option>
            ))}
          </select>
        </label>
        {session.review_policy === "fast_safe_auto" && (
          <label className="toolbar-delay">
            <span>{t("Review window")}</span>
            <span>
              <input
                aria-label={t("Review window in seconds")}
                max={60}
                min={0}
                onBlur={(event) =>
                  void updatePublicationDelay(event.currentTarget.valueAsNumber)
                }
                onChange={(event) => {
                  if (!Number.isNaN(event.currentTarget.valueAsNumber)) {
                    setSession({
                      ...session,
                      auto_publish_delay_seconds: event.currentTarget.valueAsNumber,
                    });
                  }
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter") event.currentTarget.blur();
                }}
                type="number"
                value={session.auto_publish_delay_seconds}
              />
              <small>
                {session.auto_publish_delay_seconds === 0
                  ? t("Immediate")
                  : t("seconds")}
              </small>
            </span>
          </label>
        )}
        <div className="toolbar-actions">
          <button
            className={`button button--live ${
              listening ? "is-live" : ""
            }`}
            disabled={busy || !sessionModelsReady}
            onClick={toggleListening}
            type="button"
          >
            <i />
            {listening
              ? t("Pause")
              : sessionModelsReady
                ? t("Go live")
                : t("Starting services")}
          </button>
          <button
            className="button button--danger button--quiet-danger"
            disabled={busy}
            onClick={endSession}
            type="button"
          >
            {t("End")}
          </button>
        </div>
      </div>
    ) : undefined;

  if (authEnabled && !authenticated) {
    return (
      <main className="login-shell">
        <form className="login-card" onSubmit={logIn}>
          <LanguageSwitcher />
          <div className="brand-mark" lang="ar">ب</div>
          <p className="eyebrow">{t("Bayān operator")}</p>
          <h1>{t("Moderator sign in")}</h1>
          <p>{t("Use the venue administrator password configured on this Mac.")}</p>
          <label>
            {t("Password")}
            <input
              type="password"
              autoFocus
              value={password}
              onChange={(event) => setPassword(event.target.value)}
            />
          </label>
          {error && <p className="inline-error" dir="auto">{translateRuntimeText(error, t)}</p>}
          <button className="button button--primary" disabled={busy}>{t("Sign in")}</button>
        </form>
      </main>
    );
  }

  return (
    <div className="focused-studio">
      <StudioHeader
        activeView={activeView}
        advanced={advancedEnabled}
        controls={liveHeaderControls}
        onAdvanced={() => setAdvancedEnabled((current) => !current)}
        onAudience={() => setAudienceDrawerOpen(true)}
        onView={setActiveView}
        publishedCount={published.length}
        sessionActive={Boolean(session)}
        status={headerStatus}
        statusTone={statusTone}
        title={session?.title ?? t("Prepare the live room")}
      />

      <main className="focused-studio__main">
        {!window.isSecureContext && readiness?.relay.secure_lan_url && (
          <section className="secure-context-warning" role="alert">
            <div>
              <strong>{t("Secure access is required for this microphone.")}</strong>
              <span>{t("Open the secure studio before starting capture.")}</span>
            </div>
            <a className="button button--primary" href={readiness.relay.secure_lan_url}>
              {t("Open secure studio")}
            </a>
          </section>
        )}

        {!session ? (
          <section className="production-preflight">
            <div className={`readiness-summary ${readiness?.ready ? "is-ready" : ""}`} role="status">
              <Icon name={readiness?.ready ? "check" : "settings"} />
              <div>
                <strong>
                  {readiness?.ready
                    ? t("Ready to prepare")
                    : readiness
                      ? t("Setup needs attention")
                      : t("Starting services")}
                </strong>
                <span>
                  {readiness?.ready
                    ? t("Speech, translation, and references are available.")
                    : readiness?.warnings[0]
                      ? translateRuntimeText(readiness.warnings[0], t)
                      : t("Checking local services…")}
                </span>
              </div>
            </div>

            <form className="production-setup-card" onSubmit={prepareSession}>
              <header>
                <p className="eyebrow">{t("New session")}</p>
                <h2>{t("Prepare captions")}</h2>
              </header>
              <div className="production-form-grid production-session-grid">
                <label className="span-full">
                  {t("Session title")}
                  <input
                    dir="auto"
                    required
                    minLength={2}
                    value={setup.title}
                    onChange={(event) => setSetup({ ...setup, title: event.target.value })}
                  />
                </label>
                <label>
                  {t("Speaker")}
                  <input
                    dir="auto"
                    required
                    minLength={2}
                    value={setup.speaker}
                    onChange={(event) => setSetup({ ...setup, speaker: event.target.value })}
                  />
                </label>
                <label>
                  {t("Audio profile")}
                  <select
                    value={setup.input_profile}
                    onChange={(event) =>
                      setSetup({ ...setup, input_profile: event.target.value as InputProfile })
                    }
                  >
                    <option value="line">{t("Mixer / line feed")}</option>
                    <option value="microphone">{t("Room microphone")}</option>
                  </select>
                </label>
                <label>
                  {t("Audio input")}
                  <select
                    value={deviceId}
                    onChange={(event) => setDeviceId(event.target.value)}
                    disabled={testingInput}
                  >
                    <option value="">{t("System default")}</option>
                    {devices.map((device, index) => (
                      <option value={device.deviceId} key={device.deviceId}>
                        {device.label || t("Audio input {{number}}", { number: index + 1 })}
                      </option>
                    ))}
                  </select>
                </label>
                <label
                  className={`publication-policy-field ${
                    setup.review_policy === "review_all" ? "span-full" : ""
                  }`}
                >
                  {t("Publication policy")}
                  <select
                    value={setup.review_policy}
                    onChange={(event) =>
                      setSetup({ ...setup, review_policy: event.target.value as ReviewPolicy })
                    }
                  >
                    <option value="fast_safe_auto">{t("Auto ordinary speech")}</option>
                    <option value="review_all">{t("Review every caption")}</option>
                  </select>
                </label>
                {setup.review_policy === "fast_safe_auto" && (
                  <label className="review-window-field">
                    {t("Review window")}
                    <span className="number-with-unit">
                      <input
                        max={60}
                        min={0}
                        type="number"
                        value={setup.auto_publish_delay_seconds}
                        onChange={(event) =>
                          setSetup({
                            ...setup,
                            auto_publish_delay_seconds: Math.max(
                              0,
                              Math.min(60, event.currentTarget.valueAsNumber || 0),
                            ),
                          })
                        }
                      />
                      <small>
                        {setup.auto_publish_delay_seconds === 0
                          ? t("Immediate publication")
                          : t("seconds")}
                      </small>
                    </span>
                  </label>
                )}
                <fieldset className="target-language-field span-full">
                  <legend>{t("Audience languages")}</legend>
                  <div>
                    {([
                      ["en", t("English")],
                      ["de", t("German")],
                    ] as const).map(([locale, label]) => {
                      const checked = setup.target_locales.includes(locale);
                      return (
                        <label key={locale}>
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={checked && setup.target_locales.length === 1}
                            onChange={() =>
                              setSetup({
                                ...setup,
                                target_locales: checked
                                  ? setup.target_locales.filter((value) => value !== locale)
                                  : [...setup.target_locales, locale],
                              })
                            }
                          />
                          <span>{label}</span>
                        </label>
                      );
                    })}
                  </div>
                </fieldset>
              </div>

              <div className="signal-check">
                <div>
                  <span>{t("Input signal")}</span>
                  <strong>
                    {telemetry.peak > 0.98
                      ? t("Clipping—lower the mixer gain")
                      : testingInput
                        ? telemetry.rms > 0.01
                          ? t("Signal detected")
                          : t("Listening for signal")
                        : t("Not tested")}
                  </strong>
                </div>
                <div className="meter">
                  <i style={{ width: `${Math.min(100, telemetry.peak * 100)}%` }} />
                </div>
                <button className="button button--quiet" type="button" onClick={toggleInputTest}>
                  {testingInput ? t("Stop test") : t("Test signal")}
                </button>
                <button className="text-button" type="button" onClick={refreshInputs}>
                  {t("Refresh inputs")}
                </button>
              </div>

              {advancedEnabled && (
                <section className="advanced-panel">
                  <header>
                    <Icon name="settings" />
                    <div>
                      <strong>{t("Advanced session settings")}</strong>
                      <span>{t("Optional controls for transcription and terminology.")}</span>
                    </div>
                  </header>
                  <div className="production-form-grid">
                    <label>
                      {t("Transcription mode")}
                      <select
                        value={setup.asr_engine}
                        onChange={(event) =>
                          setSetup({ ...setup, asr_engine: event.target.value as AsrEngine })
                        }
                      >
                        <option
                          value="adaptive"
                          disabled={!readiness?.nemotron_asr?.available && !readiness?.local_asr.available}
                        >
                          {t("Verified")}
                        </option>
                        <option
                          value="nemotron"
                          disabled={!readiness?.nemotron_asr?.available}
                        >
                          {t("Fast local")}
                        </option>
                      </select>
                    </label>
                    <label>
                      {t("Names and terms")}
                      <input
                        dir="rtl"
                        value={setup.phrase_hints}
                        onChange={(event) => setSetup({ ...setup, phrase_hints: event.target.value })}
                      />
                      <small>
                        {t("Used for review suggestions only; never inserted into speech.")}
                      </small>
                    </label>
                  </div>
                  <div className="readiness-list">
                    <EngineRow
                      label={t("Live transcription")}
                      detail={readiness?.nemotron_asr?.model ?? readiness?.local_asr.model ?? "Nemotron"}
                      available={Boolean(readiness?.nemotron_asr?.available || readiness?.local_asr.available)}
                    />
                    <EngineRow
                      label={t("Verification")}
                      detail={readiness?.cohere_asr.model ?? "Cohere"}
                      available={Boolean(readiness?.cohere_asr.available)}
                      standby={Boolean(
                        readiness?.cohere_asr.configured &&
                        !readiness?.cohere_asr.available
                      )}
                    />
                    <EngineRow
                      label={t("Translation")}
                      detail={readiness?.local_translation.model ?? "Hy-MT2 1.8B"}
                      available={Boolean(readiness?.local_translation.available)}
                    />
                    <EngineRow
                      label={t("Reference library")}
                      detail={`${(readiness?.references.local_database?.quran_ayahs ?? 0).toLocaleString(uiLanguage)} ${t("ayat")} · ${(readiness?.references.local_database?.hadiths ?? 0).toLocaleString(uiLanguage)} ${t("hadith records")}`}
                      available={Boolean(readiness?.references.local_database?.quran_ayahs)}
                    />
                  </div>
                </section>
              )}

              {error && <p className="inline-error" dir="auto">{translateRuntimeText(error, t)}</p>}
              <footer className="setup-actions">
                <button
                  className="button button--primary button--large"
                    disabled={busy}
                >
                  {t("Prepare session")}
                </button>
                <small>{t("Audio remains temporary and is not saved.")}</small>
              </footer>
            </form>
          </section>
        ) : (
          <>
            {captureConflict && (
              <section className="capture-conflict" role="alert">
                <div>
                  <strong>{t("Audio is active on another device")}</strong>
                  <span>
                    {t("{{owner}} currently owns the microphone.", {
                      owner: captureConflict.owner,
                    })}
                  </span>
                </div>
                <button
                  className="button button--primary"
                  disabled={busy}
                  onClick={() => beginListening(true)}
                  type="button"
                >
                  {t("Move capture to this device")}
                </button>
                <button
                  aria-label={t("Dismiss")}
                  className="icon-button"
                  onClick={() => setCaptureConflict(null)}
                  type="button"
                >
                  ×
                </button>
              </section>
            )}

            {Object.keys(pipelineIssues).length > 0 && (
              <section className="pipeline-issues" aria-live="polite">
                {Object.entries(pipelineIssues).map(([key, issue]) => (
                  <div key={key}>
                    <Icon name="warning" />
                    <span>{translateRuntimeText(issue.message, t)}</span>
                    {issue.persistent && (
                      <button
                        className="text-button"
                        onClick={() =>
                          setPipelineIssues((current) => {
                            const next = { ...current };
                            delete next[key];
                            return next;
                          })
                        }
                        type="button"
                      >
                        {t("Acknowledge")}
                      </button>
                    )}
                  </div>
                ))}
              </section>
            )}

            {error && <p className="global-error" dir="auto">{translateRuntimeText(error, t)}</p>}

            {session.status === "ended" && (
              <section className="production-completion">
                <span className="completion-mark"><Icon name="check" /></span>
                <div>
                  <p className="eyebrow">{t("Session complete")}</p>
                  <h2>{t("Transcript ready")}</h2>
                  <p>{t("Download the transcript or remove it from this Mac.")}</p>
                </div>
                <div>
                  {endedUndoUntil && (
                    <button
                      className="button button--primary"
                      disabled={busy}
                      onClick={reopenEndedSession}
                    >
                      {t("Reopen session")}
                    </button>
                  )}
                  <a className="button button--primary" href={`/api/v2/sessions/${session.id}/export.zip`}>
                    {t("Download ZIP")}
                  </a>
                  <a className="button button--quiet" href={`/api/v2/sessions/${session.id}/export.txt`}>
                    {t("Download text")}
                  </a>
                  <button className="button button--danger" disabled={busy} onClick={deleteSession}>
                    {t("Delete session")}
                  </button>
                </div>
              </section>
            )}

            {activeView === "studio" && (
              <div className="combined-studio-workspace">
                <section className="review-workspace" aria-labelledby="review-heading">
                <header className="workspace-heading">
                  <h2 id="review-heading">{t("Live transcript and review")}</h2>
                  {listening && (
                    <span className="live-indicator">{t("Listening")}</span>
                  )}
                </header>
                <CaptionTabs
                  includeLive={liveTabAvailable}
                  listening={listening}
                  onSelect={selectCaptionTab}
                  segments={pendingQueue}
                  selectedId={selectedSegmentId}
                />
                {selectedPending ? (
                  <div className="review-layout">
                    <div className="active-review">
                      <SegmentCard
                        advanced={advancedEnabled}
                        canPublish={
                          selectedPending.id === pendingQueue[0]?.id &&
                          [
                            "auto_pending",
                            "queued",
                            "review_required",
                          ].includes(selectedPending.stage)
                        }
                        key={selectedPending.id}
                        latestModeratorRevision={
                          moderatorRevisions[selectedPending.id]
                        }
                        onChange={(incoming) =>
                          setSegments((current) => upsert(current, incoming))
                        }
                        onDiscard={removeCaptionFromReview}
                        queuePosition={
                          pendingQueue.findIndex((item) => item.id === selectedPending.id) + 1
                        }
                        segment={selectedPending}
                        targetLocales={session.target_locales}
                      />
                    </div>
                  </div>
                ) : (
                  <div className="active-review unified-review-surface">
                    <article className="segment-card segment-card--live-only">
                      <section className="review-field review-field--arabic">
                        <header>
                          <span>{t("Arabic")}</span>
                        </header>
                        <UnifiedArabicFlow
                          listening={listening}
                          transcript={liveTranscript}
                        />
                      </section>
                    </article>
                  </div>
                )}
                {advancedEnabled && (
                  <div className="unified-review-metrics">
                      <div className="monitor-metrics">
                        <span>
                          {t("Buffer")}{" "}
                          <strong>
                            {telemetry.bufferedSeconds.toFixed(1)}s
                          </strong>
                        </span>
                        <span>
                          {t("Acknowledged")}{" "}
                          <strong>#{telemetry.acknowledgedSeq}</strong>
                        </span>
                        <span>
                          {t("ASR")}{" "}
                          <strong>
                            {segments.at(-1)?.asr_latency_ms
                              ? `${segments.at(-1)?.asr_latency_ms}ms`
                              : "—"}
                          </strong>
                        </span>
                        {session.target_locales.map((locale) => (
                          <span key={locale}>
                            {locale.toUpperCase()}{" "}
                            <strong>
                              {segments.at(-1)?.translation_latencies_ms?.[
                                locale
                              ]
                                ? `${segments.at(-1)?.translation_latencies_ms?.[
                                    locale
                                  ]}ms`
                                : "—"}
                            </strong>
                          </span>
                        ))}
                        <span>
                          {t("Engine")}{" "}
                          <strong>{selectedAsrLabel}</strong>
                        </span>
                        <span>
                          {t("Shortcuts")}{" "}
                          <strong dir="ltr">
                            J/K · N · Alt+L · Alt+Enter
                          </strong>
                        </span>
                      </div>
                  </div>
                )}
                </section>
              </div>
            )}

            {activeView === "published" && (
              <section className="published-workspace" aria-labelledby="published-heading">
                <header className="workspace-heading">
                  <div>
                    <p className="eyebrow">{t("Audience history")}</p>
                    <h2 id="published-heading">{t("Published captions")}</h2>
                  </div>
                </header>
                <div className="production-history-list">
                  {published.slice().reverse().map((segment) => (
                    <SegmentCard
                      advanced={advancedEnabled}
                      key={segment.id}
                      latestModeratorRevision={
                        moderatorRevisions[segment.id]
                      }
                      onChange={(incoming) => setSegments((current) => upsert(current, incoming))}
                      onDiscard={(segmentId) =>
                        setSegments((current) =>
                          current.filter((item) => item.id !== segmentId),
                        )
                      }
                      segment={segment}
                      targetLocales={session.target_locales}
                    />
                  ))}
                  {published.length === 0 && (
                    <div className="production-empty-state">
                      <span><Icon name="history" /></span>
                      <h3>{t("Nothing published yet")}</h3>
                      <p>{t("Approved captions will be kept here.")}</p>
                    </div>
                  )}
                </div>
              </section>
            )}

            {advancedEnabled && (
              <section className="advanced-operations">
                <header className="workspace-heading">
                  <div>
                    <p className="eyebrow">{t("Advanced")}</p>
                    <h2>{t("Diagnostics and recovery")}</h2>
                  </div>
                </header>
                <div className="advanced-operations__grid">
                  <form className="recovery-card" onSubmit={injectFallback}>
                    <div>
                      <strong>{t("Manual transcript")}</strong>
                      <p>{t("Add Arabic text when live transcription cannot be used.")}</p>
                    </div>
                    <textarea
                      dir="rtl"
                      lang="ar"
                      value={fallbackText}
                      onChange={(event) => setFallbackText(event.target.value)}
                      placeholder="اكتب النص العربي هنا"
                    />
                    <button className="button button--quiet" disabled={busy || !fallbackText.trim()}>
                      {t("Add to review queue")}
                    </button>
                  </form>
                  <div className="diagnostics-card">
                    <strong>{t("System details")}</strong>
                    <div className="engine-grid">
                      <span>{t("Transcription")}<b>{selectedAsrLabel}</b></span>
                      <span>{t("Translation")}<b>{readiness?.local_translation.model ?? "HY-MT 1.5"}</b></span>
                      <span>{t("Quran")}<b>{(readiness?.references.local_database?.quran_ayahs ?? 0).toLocaleString(uiLanguage)}</b></span>
                      <span>{t("Hadith")}<b>{(readiness?.references.local_database?.hadiths ?? 0).toLocaleString(uiLanguage)}</b></span>
                    </div>
                  </div>
                </div>
              </section>
            )}
          </>
        )}
      </main>

      {audienceDrawerOpen && (
        <StudioDrawer
          description={t("Share captions and connect another moderator device.")}
          onClose={() => setAudienceDrawerOpen(false)}
          title={t("Audience & phone access")}
        >
          {session ? (
            <>
              <section className="drawer-preview">
                <header>
                  <strong>{t("Audience preview")}</strong>
                  <span>{published.length}</span>
                </header>
                {latestPublished ? (
                  <div>
                    {session.target_locales.map((locale) => (
                      <p key={locale} dir="ltr" lang={locale}>
                        {latestPublished.translations?.[locale]}
                      </p>
                    ))}
                    <small dir="rtl" lang="ar">{latestPublished.arabic_text}</small>
                  </div>
                ) : (
                  <p className="empty-copy">{t("Nothing is being shown yet.")}</p>
                )}
              </section>
              <section className="drawer-share">
                <div>
                  <strong>{t("Audience link")}</strong>
                  <p>{t("Scan to open captions on this venue network.")}</p>
                </div>
                {qrCode && <img src={qrCode} alt={t("Audience session QR code")} />}
                {audienceUrl && <code dir="ltr">{audienceUrl}</code>}
                <div>
                  <a className="button button--primary" href={audienceUrl} target="_blank" rel="noreferrer">
                    {t("Open audience view")}
                  </a>
                  <button
                    className="button button--quiet"
                    disabled={!audienceUrl}
                    onClick={() => void navigator.clipboard.writeText(audienceUrl)}
                    type="button"
                  >
                    {t("Copy link")}
                  </button>
                </div>
              </section>
            </>
          ) : (
            <div className="drawer-empty-copy">
              <Icon name="audience" />
              <p>{t("The audience QR code becomes available after preparing a session.")}</p>
            </div>
          )}
          <PhoneStudioAccess
            certificateQrCode={certificateQrCode}
            certificateUrl={certificateUrl}
            phoneQrCode={phoneQrCode}
            phoneStudioUrl={phoneStudioUrl}
          />
        </StudioDrawer>
      )}
    </div>
  );
}

function PhoneStudioAccess({
  certificateQrCode,
  certificateUrl,
  phoneQrCode,
  phoneStudioUrl,
}: {
  certificateQrCode: string;
  certificateUrl: string;
  phoneQrCode: string;
  phoneStudioUrl: string;
}) {
  const { t } = useI18n();
  if (!phoneStudioUrl || !certificateUrl) {
    return (
      <section className="phone-studio-panel is-unavailable">
        <p className="eyebrow">{t("Phone access")}</p>
        <h2>{t("Phone access unavailable")}</h2>
        <p>{t("Connect this Mac to the venue network, then restart the local relay.")}</p>
      </section>
    );
  }
  return (
    <section className="phone-studio-panel">
      <div>
        <p className="eyebrow">{t("Phone access")}</p>
        <h2>{t("Use this studio on a phone")}</h2>
        <p>{t("Install the venue profile once, then open the secure studio.")}</p>
      </div>
      <div className="phone-setup-grid">
        <div>
          <span className="step-number">1</span>
          <strong>{t("Trust this venue")}</strong>
          <small>{t("Install the profile and enable full trust in Certificate Settings.")}</small>
          {certificateQrCode && (
            <img src={certificateQrCode} alt={t("Venue certificate setup QR code")} />
          )}
          <a href={certificateUrl}>{t("Download Apple profile")}</a>
        </div>
        <div>
          <span className="step-number">2</span>
          <strong>{t("Open studio")}</strong>
          <small>{t("Allow microphone access. Capture from one device at a time.")}</small>
          {phoneQrCode && (
            <img src={phoneQrCode} alt={t("Phone studio QR code")} />
          )}
          <a href={phoneStudioUrl} target="_blank" rel="noreferrer">
            {t("Open secure studio")}
          </a>
        </div>
      </div>
      <code className="audience-network-url" dir="ltr">{phoneStudioUrl}</code>
      <button
        className="button button--quiet"
        type="button"
        onClick={() => void navigator.clipboard.writeText(phoneStudioUrl)}
      >
        {t("Copy phone studio link")}
      </button>
    </section>
  );
}

function EngineRow({
  label,
  detail,
  available,
  standby = false,
}: {
  label: string;
  detail: string;
  available: boolean;
  standby?: boolean;
}) {
  const { t } = useI18n();
  return (
    <div className="engine-row">
      <i className={available || standby ? "ready" : ""} />
      <div><strong>{label}</strong><small>{detail}</small></div>
      <span>
        {available
          ? t("Ready")
          : standby
            ? t("Ready for Verified mode")
            : t("Not configured")}
      </span>
    </div>
  );
}
