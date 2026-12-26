import {
  createElement,
  FormEvent,
  forwardRef,
  memo,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useReducer,
  useRef,
  useState,
  useSyncExternalStore,
  type SyntheticEvent,
} from "react";
import QRCode from "qrcode";
import { api, connectEvents, type EventConnection } from "./api";
import { OutputsPanel } from "./OutputsPanel";
import { upsertOutput } from "./captionOutputState";
import {
  CaptureInUseError,
  listAudioInputs,
  startAudioCapture,
  startInputMonitor,
  startVideoElementCapture,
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
  applySourcePresentationEvent,
  hydrateSourcePresentations,
  presentedSegment,
  sourcePresentationFromSegment,
  type SegmentSourcePresentations,
} from "./segmentPresentation";
import {
  Icon,
  StudioDrawer,
  StudioHeader,
  type StudioView,
} from "./StudioShell";
import type {
  AsrEngine,
  CaptionOutput,
  CaptureSource,
  InputProfile,
  LiveEvent,
  LiveMode,
  LiveSegment,
  LiveSession,
  MediaClockAnchor,
  MediaSourceInfo,
  Readiness,
  ReviewPolicy,
  SpeechStatus,
  TargetLocale,
  TranslationEngine,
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
  translation_engine: TranslationEngine;
  input_profile: InputProfile;
  review_policy: ReviewPolicy;
  auto_publish_delay_seconds: number;
  target_locales: TargetLocale[];
  spoken_locales: TargetLocale[];
  speech_voice: "speaker" | "neutral";
  voice_consent: boolean;
  phrase_hints: string;
  capture_source: CaptureSource;
  video_url: string;
}

// v2: device defaults saved before the single tested default existed (often
// "Hy-MT2 local" / "Local only") must not keep silently overriding it.
const modelDefaultsKey = "iltp:model-defaults:v2";
const noOutputs: CaptionOutput[] = [];

function bufferedEndAt(player: HTMLMediaElement): number {
  const { buffered, currentTime } = player;
  for (let index = 0; index < buffered.length; index += 1) {
    if (buffered.start(index) <= currentTime + 0.25 && currentTime <= buffered.end(index)) {
      return buffered.end(index);
    }
  }
  return currentTime;
}
const videoSourceKey = (sessionId: string) => `iltp:video-source:${sessionId}`;

function rememberVideoSource(sessionId: string, source: MediaSourceInfo) {
  try {
    sessionStorage.setItem(videoSourceKey(sessionId), JSON.stringify(source));
  } catch {
    // Storage can be unavailable in a restricted browser; playback still works.
  }
}

const baseSetup: SetupState = {
  title: "Friday Khutbah",
  speaker: "Imam",
  // The one tested default (docs/evaluation.md). Verified: Nemotron live
  // words, each caption checked by Cohere before it is translated and
  // published (dev WER 7.5% vs 14.3% for Fast). Automatic translation uses
  // DeepL with context when configured, otherwise the local Hy-MT model.
  mode: "cloud_allowed",
  asr_engine: "adaptive",
  translation_engine: "auto",
  input_profile: "line",
  review_policy: "fast_safe_auto",
  auto_publish_delay_seconds: 0,
  target_locales: ["en", "de"],
  // Spoken translation is off unless chosen under Advanced.
  spoken_locales: [],
  // The voice is learned live from whoever speaks, once consent is confirmed.
  speech_voice: "speaker",
  voice_consent: false,
  phrase_hints: "",
  capture_source: "device",
  video_url: "",
};

function initialSetup(): SetupState {
  try {
    const saved = JSON.parse(localStorage.getItem(modelDefaultsKey) || "{}");
    return {
      ...baseSetup,
      asr_engine: saved.asr_engine ?? baseSetup.asr_engine,
      translation_engine: saved.translation_engine ?? baseSetup.translation_engine,
      mode: saved.mode ?? baseSetup.mode,
    };
  } catch {
    return baseSetup;
  }
}

interface UnifiedArabicFlowProps {
  listening: boolean;
  resolvingBoundary: boolean;
  transcript: LiveTranscriptState;
}

function UnifiedArabicFlow({
  listening,
  resolvingBoundary,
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
        {listening && resolvingBoundary && (
          <small className="unified-arabic-flow__progress" dir="auto">
            {t("Listening continuously · checking the next words")}
          </small>
        )}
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

interface MediaClock {
  get: () => number;
  set: (seconds: number) => void;
  subscribe: (listener: () => void) => () => void;
}

// The video position changes ~4x/s. Keeping it outside React state means a
// timeupdate re-renders only the scrubber, not the whole studio.
function createMediaClock(): MediaClock {
  let seconds = 0;
  const listeners = new Set<() => void>();
  return {
    get: () => seconds,
    set: (next) => {
      if (next === seconds) return;
      seconds = next;
      listeners.forEach((listener) => listener());
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

function VideoScrubber({
  clock,
  durationSeconds,
  disabled,
  onSeek,
}: {
  clock: MediaClock;
  durationSeconds: number | null;
  disabled: boolean;
  onSeek: (seconds: number) => void;
}) {
  const { t } = useI18n();
  const position = useSyncExternalStore(clock.subscribe, clock.get);
  return (
    <div className="video-test-player__scrubber">
      <input
        aria-label={t("Video position")}
        disabled={disabled}
        max={Math.max(1, durationSeconds ?? 1)}
        min={0}
        onChange={(event) => onSeek(event.currentTarget.valueAsNumber)}
        step={0.1}
        type="range"
        value={Math.min(position, durationSeconds ?? position)}
      />
      <output>
        {formatMediaDuration(position)} / {formatMediaDuration(durationSeconds ?? 0)}
      </output>
    </div>
  );
}

function formatMediaDuration(totalSeconds: number): string {
  const rounded = Math.max(0, Math.round(totalSeconds));
  const hours = Math.floor(rounded / 3600);
  const minutes = Math.floor((rounded % 3600) / 60);
  const seconds = rounded % 60;
  return hours > 0
    ? `${hours}:${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`
    : `${minutes}:${String(seconds).padStart(2, "0")}`;
}

interface SignalMeterHandle {
  update: (telemetry: AudioTelemetry) => void;
}

const SignalMeter = memo(forwardRef<SignalMeterHandle, { label: string }>(
  function SignalMeter({ label }, ref) {
    const [peak, setPeak] = useState(0);
    useImperativeHandle(
      ref,
      () => ({
        update: (next) => setPeak(next.peak),
      }),
      [],
    );
    return (
      <div
        className="meter"
        aria-label={`${label} ${Math.round(peak * 100)}%`}
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(peak * 100)}
      >
        <span style={{ width: `${Math.min(100, peak * 100)}%` }} />
      </div>
    );
  },
));

export function ModeratorApp() {
  const { language: uiLanguage, t } = useI18n();
  const [authEnabled, setAuthEnabled] = useState(false);
  const [authenticated, setAuthenticated] = useState(false);
  const [password, setPassword] = useState("");
  const [readiness, setReadiness] = useState<Readiness | null>(null);
  const [setup, setSetup] = useState(initialSetup);
  const [defaultsSaved, setDefaultsSaved] = useState(false);
  const [session, setSession] = useState<LiveSession | null>(null);
  const [sessionModelsReady, setSessionModelsReady] = useState(false);
  const [segments, setSegments] = useState<LiveSegment[]>([]);
  const [outputs, setOutputs] = useState<CaptionOutput[]>([]);
  const [sourcePresentations, setSourcePresentations] =
    useState<SegmentSourcePresentations>({});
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
  // Mutes only the studio's playback of the test video (muted by default).
  // Capture continues; Safari's own tab mute would pause it once the tab is
  // in the background.
  const [videoSoundMuted, setVideoSoundMuted] = useState(true);
  const videoSoundMutedRef = useRef(true);
  const [resolvingBoundary, setResolvingBoundary] = useState(false);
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
  const [speechStatus, setSpeechStatus] = useState<SpeechStatus | null>(null);
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(null);
  const reviewerChoseTab = useRef(false);
  const [moderatorRevisions, setModeratorRevisions] = useState<
    Record<string, number>
  >({});
  const [error, setError] = useState("");
  const [flaggedAt, setFlaggedAt] = useState(0);
  const [busy, setBusy] = useState(false);
  const [captureConflict, setCaptureConflict] = useState<{
    owner: string;
  } | null>(null);
  const [endedUndoUntil, setEndedUndoUntil] = useState<number | null>(null);
  const [mediaSource, setMediaSource] = useState<MediaSourceInfo | null>(null);
  const [mediaPlayerGeneration, setMediaPlayerGeneration] = useState(0);
  const [mediaResumeAt, setMediaResumeAt] = useState(0);
  const [mediaClock] = useState(createMediaClock);
  const setMediaPosition = mediaClock.set;
  const [mediaFailed, setMediaFailed] = useState(false);
  const [checkpointState, setCheckpointState] = useState("");
  const eventConnection = useRef<EventConnection | null>(null);
  const capture = useRef<LiveAudioCapture | null>(null);
  const inputMonitor = useRef<LiveAudioCapture | null>(null);
  // Test videos play as audio only: the picture is never needed, and
  // decoding it cost CPU, GPU memory and network. Capture, recovery and
  // seeking use this element.
  const videoElement = useRef<HTMLMediaElement | null>(null);
  const videoRecovery = useRef({
    inFlight: false,
    resume: false,
    resuming: false,
    operatorPaused: false,
    attempts: 0,
    startedAt: 0,
    generation: 0,
    lastPosition: 0,
    lastProgressAt: 0,
    lastBufferedEnd: 0,
    lastBufferProgressAt: 0,
  });
  const headerSignalMeter = useRef<SignalMeterHandle | null>(null);
  const testSignalMeter = useRef<SignalMeterHandle | null>(null);
  const lastTelemetryRenderAt = useRef(0);
  const captureId = useRef(crypto.randomUUID());
  const captureLabel = useRef(
    /iPhone|iPad|Android|Mobile/i.test(navigator.userAgent)
      ? "Phone moderator"
      : "Studio moderator",
  );
  const updateTelemetry = useCallback((next: AudioTelemetry) => {
    headerSignalMeter.current?.update(next);
    testSignalMeter.current?.update(next);
    const now = performance.now();
    if (next.peak === 0 || now - lastTelemetryRenderAt.current >= 750) {
      lastTelemetryRenderAt.current = now;
      setTelemetry(next);
    }
  }, []);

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
  const presentedPendingQueue = useMemo(
    () =>
      pendingQueue.map((segment) =>
        presentedSegment(segment, sourcePresentations[segment.id]),
      ),
    [pendingQueue, sourcePresentations],
  );
  const liveTabSelected = selectedSegmentId === LIVE_CAPTION_TAB_ID;
  const selectedPending = liveTabSelected
    ? null
    : pendingQueue.find((segment) => segment.id === selectedSegmentId) ??
      pendingQueue[0] ??
      null;
  // Reuse the memoized presentation so the memoized SegmentCard keeps a
  // stable segment prop between unrelated studio renders.
  const selectedPresentedPending = selectedPending
    ? presentedPendingQueue.find((segment) => segment.id === selectedPending.id) ??
      presentedSegment(selectedPending, sourcePresentations[selectedPending.id])
    : null;
  const outputsBySegment = useMemo(() => {
    const grouped = new Map<string, CaptionOutput[]>();
    for (const output of outputs) {
      const existing = grouped.get(output.segment_id);
      if (existing) existing.push(output);
      else grouped.set(output.segment_id, [output]);
    }
    return grouped;
  }, [outputs]);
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
  const cpuSpeech = readiness?.asr_engines?.whisper_cpu;
  const cpuSelected = setup.asr_engine === "whisper_cpu";
  const deepLReady = readiness?.translation_engines?.deepl?.available;
  const usesDeepL = setup.mode === "cloud_allowed" && deepLReady &&
    (setup.translation_engine === "auto" || setup.translation_engine === "deepl");
  useEffect(() => {
    if (cpuSpeech?.available && !readiness?.nemotron_asr?.available && !cpuSelected) {
      setSetup((current) => ({
        ...current,
        asr_engine: "whisper_cpu",
        translation_engine: current.mode === "cloud_allowed" && deepLReady && current.translation_engine === "auto"
          ? "deepl" : current.translation_engine,
        review_policy: "review_all",
      }));
    }
  }, [cpuSpeech?.available, readiness?.nemotron_asr?.available, cpuSelected, deepLReady]);
  const selectedAsrLabel =
    session?.selected_asr === "unavailable"
      ? t("Not configured")
      : session?.asr_engine === "adaptive"
        ? t("Verified")
        : session?.asr_engine === "nemotron"
          ? t("Fast local")
          : session?.asr_engine === "cohere_arabic"
            ? t("Cohere-assisted")
            : session?.asr_engine === "speechmatics"
              ? t("Speechmatics cloud")
              : session?.asr_engine === "whisper_cpu" ? "Whisper Small (CPU)" : t("WhisperKit recovery");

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

  const removeCaptionFromReview = useCallback((segmentId: string) => {
    reviewerChoseTab.current = false;
    setSelectedSegmentId(null);
    setSegments((current) =>
      current.filter((item) => item.id !== segmentId),
    );
    setSourcePresentations((current) => {
      const next = { ...current };
      delete next[segmentId];
      return next;
    });
  }, []);

  const applyModeratorSegment = useCallback((incoming: LiveSegment) => {
    setSegments((current) => upsert(current, incoming));
    setSourcePresentations((current) => ({
      ...current,
      [incoming.id]: sourcePresentationFromSegment(incoming),
    }));
  }, []);

  useEffect(() => {
    async function restoreSession() {
      const sessions = await api<LiveSession[]>("/api/v2/sessions");
      // Always recover a real live room. A preflight draft is recoverable only
      // if model selection succeeded; older builds persisted unavailable
      // drafts and then trapped every reload on an endless warming screen.
      const candidate =
        sessions.find((item) => item.status === "live") ??
        sessions.find(
          (item) =>
            item.status === "preflight" &&
            item.selected_asr !== "unavailable" &&
            item.selected_translation !== "unavailable",
        );
      if (!candidate) return;
      const [restored, restoredSegments] = await Promise.all([
        api<LiveSession>(`/api/v2/sessions/${candidate.id}`),
        api<LiveSegment[]>(`/api/v2/sessions/${candidate.id}/segments`),
      ]);
      setSession(restored);
      try {
        const saved = sessionStorage.getItem(videoSourceKey(restored.id));
        const anchors = await api<MediaClockAnchor[]>(
          `/api/v2/sessions/${restored.id}/sync`,
        ).catch(() => []);
        const latestVideo = [...anchors].reverse().find(
          (anchor) => anchor.kind === "video" && anchor.source_id.startsWith("video:"),
        );
        if (saved || latestVideo) {
          const persisted = saved ? JSON.parse(saved) as MediaSourceInfo : null;
          const sourceId = latestVideo?.source_id.slice("video:".length) ?? persisted?.id;
          if (sourceId) {
            setMediaSource(persisted ?? await api<MediaSourceInfo>(
              `/api/v2/media-sources/${sourceId}`,
            ).catch(() => ({
              id: sourceId,
              title: restored.title,
              duration_seconds: null,
              uploader: null,
              webpage_url: "",
              extractor: null,
              content_url: `/api/v2/media-sources/${sourceId}/content`,
            })));
            setMediaResumeAt(latestVideo?.media_seconds ?? 0);
            setMediaPosition(latestVideo?.media_seconds ?? 0);
          }
        }
      } catch {
        // Session restoration still succeeds if video metadata is unavailable.
      }
      setSessionModelsReady(false);
      setSegments(restoredSegments);
      setSourcePresentations(hydrateSourcePresentations(restoredSegments));
      setActiveView("studio");
      setPipelineState(
        restored.status === "live" ? "Ready to resume capture" : "Ready to go live",
      );
      attachEvents(restored);
    }

    // Session restoration must not wait for model/reference diagnostics. A
    // slow readiness probe previously left an existing live room hidden on
    // the setup page even though its captions were already in SQLite.
    void api<Readiness>("/api/v2/health/ready")
      .then((ready) => {
        setReadiness(ready);
      })
      .catch(() => undefined);
    void api<{ authentication_enabled: boolean }>("/api/v2/auth/status")
      .then(async (auth) => {
        setAuthEnabled(auth.authentication_enabled);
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
    const asrReady = Boolean(readiness?.asr_engines?.[setup.asr_engine]?.available);
    const translationReady = Boolean(
      readiness?.translation_engines?.[setup.translation_engine]?.available,
    );
    if (asrReady && translationReady) {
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
    const timer = window.setInterval(refresh, 10_000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [
    readiness?.asr_engines,
    readiness?.translation_engines,
    setup.asr_engine,
    setup.translation_engine,
  ]);

  useEffect(() => {
    if (!session || session.status === "ended") {
      setSessionModelsReady(false);
      return;
    }
    let cancelled = false;
    let timer: number | undefined;
    const check = () => {
      void api<{
        ready: boolean;
        state: "warming" | "retrying" | "ready" | "degraded";
        services: Record<string, string>;
      }>(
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
            setPipelineState(
              result.state === "retrying"
                ? "Retrying accuracy specialist"
                : result.state === "degraded"
                  ? "Restoring local services"
                  : "Starting services",
            );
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
    if (event.payload.output) {
      const output = event.payload.output;
      setOutputs((current) => upsertOutput(current, output));
      return;
    }
    if (event.type === "stream.snapshot") {
      setOutputs(event.payload.outputs ?? []);
      const snapshotSession = event.payload.session;
      const snapshotSegments = event.payload.segments;
      if (snapshotSession) {
        setSession((current) => ({
          ...snapshotSession,
          audience_token: current?.audience_token ?? snapshotSession.audience_token,
        }));
      }
      if (snapshotSegments) {
        setSegments(snapshotSegments);
        setSourcePresentations(hydrateSourcePresentations(snapshotSegments));
      }
      dispatchLiveTranscript({
        type: "syncDraft",
        draft: event.payload.live_draft ?? null,
        revision: Number(
          event.payload.live_draft?.revision ??
            event.payload.draft_revision ??
            0,
        ),
        tokenCursor: Number(
          event.payload.live_draft?.token_cursor ??
            event.payload.token_cursor ??
            0,
        ),
      });
      return;
    }
    if (event.type === "asr.checkpoint_verifying") {
      setCheckpointState("Checking recent speech");
      return;
    }
    if (event.type === "asr.checkpoint_verified") {
      setCheckpointState(event.payload.status === "timed_out"
        ? "Accuracy check retrying · audience output held"
        : event.payload.status === "review_required" ? "Recent speech needs review" : "Recent speech verified");
      return;
    }
    if (event.type === "segments.discarded") {
      const discarded = Array.isArray(event.payload.segment_ids)
        ? event.payload.segment_ids.map(String)
        : [];
      setOutputs((current) => current.filter((output) => !discarded.includes(output.segment_id)));
      setSegments((current) =>
        current.filter((segment) => !discarded.includes(segment.id)),
      );
      setSourcePresentations((current) =>
        Object.fromEntries(
          Object.entries(current).filter(([id]) => !discarded.includes(id)),
        ),
      );
      setSelectedSegmentId((current) => {
        if (!current || !discarded.includes(current)) return current;
        reviewerChoseTab.current = false;
        return null;
      });
      return;
    }
    if (event.type === "asr.partial") {
      setResolvingBoundary(false);
      if ("live_draft" in event.payload) {
        dispatchLiveTranscript({
          type: "syncDraft",
          draft: event.payload.live_draft ?? null,
          revision: Number(event.payload.draft_revision ?? 0),
          tokenCursor: Number(event.payload.token_cursor ?? 0),
        });
      } else {
        dispatchLiveTranscript({
          type: "partial",
          utteranceId: String(event.payload.utterance_id || "legacy-active"),
          text: String(event.payload.text ?? ""),
          stableText: String(event.payload.stable_text ?? ""),
        });
      }
      setPipelineState("Transcribing");
      return;
    }
    if (event.type === "asr.progress") {
      const resolving = event.payload.status === "resolving_boundary";
      setResolvingBoundary(resolving);
      if (resolving) {
        setPipelineState("Listening continuously · checking the next words");
      }
      return;
    }
    if (event.type === "pipeline.degraded" || event.type === "audio.gap") {
      const reason = String(event.payload.reason ?? "audio gap");
      const message = String(event.payload.message ?? reason);
      const component =
        event.type === "audio.gap"
          ? "audio_gap"
          : String(event.payload.component ?? reason.split(":")[0]);
      setPipelineIssues((current) => ({
        ...current,
        [component]: {
          component,
          message,
          occurredAt: event.occurred_at,
          persistent: event.type === "audio.gap",
        },
      }));
      setPipelineState(`Degraded · ${message}`);
    } else if (event.type === "pipeline.recovered") {
      const component = String(event.payload.component ?? "");
      const remainingReasons = Array.isArray(event.payload.remaining_reasons)
        ? event.payload.remaining_reasons.map(String)
        : null;
      setPipelineIssues((current) => {
        if (remainingReasons) {
          const remainingComponents = new Set(
            remainingReasons.map((reason) => reason.split(":", 1)[0]),
          );
          return Object.fromEntries(
            Object.entries(current).filter(
              ([key, issue]) => issue.persistent || remainingComponents.has(key),
            ),
          );
        }
        const next = { ...current };
        delete next[component];
        for (const key of Object.keys(next)) {
          if (key.startsWith(`${component}_`)) delete next[key];
        }
        return next;
      });
      setPipelineState("Live · recovered");
    } else if (event.type === "asr.final") {
      setResolvingBoundary(false);
      if ("live_draft" in event.payload) {
        dispatchLiveTranscript({
          type: "syncDraft",
          draft: event.payload.live_draft ?? null,
          revision: Number(event.payload.draft_revision ?? 0),
          tokenCursor: Number(event.payload.token_cursor ?? 0),
        });
      } else if (event.payload.segment) {
        dispatchLiveTranscript({
          type: "final",
          utteranceId: String(event.payload.utterance_id || "legacy-active"),
          segment: event.payload.segment,
          semanticPending: Boolean(event.payload.semantic_pending),
          displayStableText: String(
            event.payload.display_stable_text ??
              event.payload.segment.arabic_text,
          ),
          edgeTailPending: Boolean(event.payload.edge_tail_pending),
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
      if ("live_draft" in event.payload) {
        dispatchLiveTranscript({
          type: "syncDraft",
          draft: event.payload.live_draft ?? null,
          revision: Number(event.payload.draft_revision ?? 0),
          tokenCursor: Number(
            event.payload.live_draft?.token_cursor ??
              event.payload.token_cursor ??
              0,
          ),
        });
      } else {
        dispatchLiveTranscript({
          type: "semanticReady",
          segmentId: event.payload.segment?.id ?? event.segment_id ?? null,
        });
      }
      // A completed semantic unit becomes a review tab immediately. If the
      // operator was watching Live, move to the chronological review queue;
      // never steal focus from an older caption already being reviewed.
      setSelectedSegmentId((current) => {
        if (current !== LIVE_CAPTION_TAB_ID) return current;
        reviewerChoseTab.current = false;
        return null;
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
    } else if (event.type === "segment.review_skipped") {
      // The audience moved on after the hold window; this caption stays first
      // in the review queue and can still be corrected and published late.
      setPipelineState("Held caption skipped on air · still in review");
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
      ["session.publication_settings_changed", "session.output_settings_changed"].includes(event.type) &&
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
      setSourcePresentations((current) =>
        applySourcePresentationEvent(current, event),
      );
      if (
        event.type === "segment.revised" &&
        event.payload.origin === "moderator"
      ) {
        setModeratorRevisions((current) => ({
          ...current,
          [incoming.id]: Math.max(
            current[incoming.id] ?? 0,
            incoming.revision,
          ),
        }));
      }
      // Open the completed caption immediately, even while Verified mode is
      // still refining it. Keeping that draft in Live made the same Arabic
      // appear in two tabs and obscured which words still belonged to speech.
      if (incoming.stage !== "assembling") {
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
      (message) => {
        setError(message);
        setAuthenticated(false);
      },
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
      updateTelemetry({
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
        updateTelemetry,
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
      let resolvedMedia: MediaSourceInfo | null = null;
      if (setup.capture_source === "video_url") {
        resolvedMedia = await api<MediaSourceInfo>("/api/v2/media-sources", {
          method: "POST",
          body: JSON.stringify({ url: setup.video_url.trim() }),
        });
      }
      const created = await api<LiveSession>("/api/v2/sessions", {
        method: "POST",
        body: JSON.stringify({
          title: setup.title,
          speaker: setup.speaker,
          mode: setup.mode,
          asr_engine: setup.asr_engine,
          translation_engine: setup.translation_engine,
          source_locale: "ar-SA",
          target_locale: setup.target_locales[0],
          target_locales: setup.target_locales,
          spoken_locales: setup.spoken_locales.filter((locale) =>
            setup.target_locales.includes(locale),
          ),
          speech_voice: setup.speech_voice,
          voice_consent: setup.speech_voice === "speaker" && setup.voice_consent,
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
      setMediaSource(resolvedMedia);
      if (resolvedMedia) {
        rememberVideoSource(created.id, resolvedMedia);
      }
      setMediaFailed(false);
      videoRecovery.current.resume = false;
      videoRecovery.current.inFlight = false;
      videoRecovery.current.attempts = 0;
      videoRecovery.current.operatorPaused = false;
      videoRecovery.current.generation += 1;
      setMediaResumeAt(0);
      setMediaPosition(0);
      setMediaPlayerGeneration((current) => current + 1);
      setSessionModelsReady(false);
      setSegments([]);
      setSourcePresentations({});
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

  async function beginListening(
    takeover = false,
    videoPlayer?: HTMLMediaElement,
    shouldContinue?: () => boolean,
  ): Promise<boolean> {
    if (!session) return false;
    videoRecovery.current.operatorPaused = false;
    setError("");
    if (!shouldContinue) setBusy(true);
    try {
      const started = await api<LiveSession>(
        `/api/v2/sessions/${session.id}/start`,
        { method: "POST" },
      );
      if (shouldContinue && !shouldContinue()) return false;
      setSession((current) => current ? { ...started, audience_token: current.audience_token } : started);
      if (mediaSource) {
        const player = videoPlayer ?? videoElement.current;
        if (!player) throw new Error("The video player is not ready");
        let videoCapture: LiveAudioCapture | null = null;
        try {
          videoCapture = await startVideoElementCapture(
            session.id,
            player,
            updateTelemetry,
            captureStatus,
            {
              id: captureId.current,
              label: `Video: ${mediaSource.title}`.slice(0, 80),
              takeover,
            },
          );
          if (shouldContinue && !shouldContinue()) {
            await videoCapture.stop();
            return false;
          }
          capture.current = videoCapture;
          videoCapture.setMonitorMuted?.(videoSoundMutedRef.current);
          let playTimer = 0;
          try {
            await Promise.race([
              player.play(),
              new Promise<never>((_, reject) => {
                playTimer = window.setTimeout(
                  () => reject(new Error("Video playback did not start. Press Resume live to retry.")),
                  12_000,
                );
              }),
            ]);
          } finally {
            window.clearTimeout(playTimer);
          }
          if (shouldContinue && !shouldContinue()) {
            await videoCapture.stop();
            if (capture.current === videoCapture) capture.current = null;
            return false;
          }
        } catch (caught) {
          player.pause();
          await videoCapture?.stop();
          if (capture.current === videoCapture) capture.current = null;
          if (shouldContinue && !shouldContinue()) return false;
          // MediaElementAudioSourceNode permanently binds this element even
          // when socket acquisition fails. Retry with a fresh video element.
          setMediaResumeAt(player.currentTime);
          setMediaPlayerGeneration((current) => current + 1);
          throw caught;
        }
      } else {
        capture.current = await startAudioCapture(
          session.id,
          deviceId,
          session.input_profile,
          updateTelemetry,
          captureStatus,
          {
            id: captureId.current,
            label: captureLabel.current,
            takeover,
          },
        );
        void listAudioInputs(false).then(setDevices).catch(() => undefined);
      }
      setListening(true);
      videoRecovery.current.lastPosition = videoElement.current?.currentTime ?? 0;
      videoRecovery.current.lastProgressAt = performance.now();
      videoRecovery.current.lastBufferedEnd = 0;
      videoRecovery.current.lastBufferProgressAt = performance.now();
      setResolvingBoundary(false);
      setCaptureConflict(null);
      setPipelineIssues((current) =>
        Object.fromEntries(
          Object.entries(current).filter(([, issue]) => issue.persistent),
        ),
      );
      setPipelineState("Live");
      return true;
    } catch (caught) {
      if (caught instanceof CaptureInUseError) {
        setCaptureConflict({ owner: caught.owner });
        setError("");
      } else {
        setError(caught instanceof Error ? caught.message : "Could not start audio");
      }
      return false;
    } finally {
      if (!shouldContinue) setBusy(false);
    }
  }

  async function reloadVideo() {
    if (!mediaSource || listening) return;
    setBusy(true);
    setError("");
    try {
      const webpageUrl = mediaSource.webpage_url || setup.video_url.trim();
      if (!webpageUrl) throw new Error("Paste the video URL to reload playback");
      const next = await api<MediaSourceInfo>("/api/v2/media-sources", {
        method: "POST", body: JSON.stringify({ url: webpageUrl }),
      });
      setMediaResumeAt(mediaClock.get());
      setMediaSource(next);
      if (session) rememberVideoSource(session.id, next);
      setMediaFailed(false);
      setMediaPlayerGeneration((current) => current + 1);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The video could not play. Reload the video link and try again.");
    } finally {
      setBusy(false);
    }
  }

  async function recoverVideoPlayback() {
    if (!mediaSource || !session || !listening || videoRecovery.current.inFlight
        || videoRecovery.current.operatorPaused) return;
    const recovery = videoRecovery.current;
    if (recovery.attempts >= 3) {
      setListening(false);
      setMediaFailed(true);
      setPipelineState("Video playback needs attention");
      setError("The video could not resume automatically. Reload the video link and try again.");
      return;
    }
    recovery.attempts += 1;
    recovery.inFlight = true;
    recovery.resume = true;
    recovery.resuming = false;
    recovery.startedAt = 0;
    const generation = ++recovery.generation;
    const player = videoElement.current;
    const position = player?.currentTime ?? mediaClock.get();
    setPipelineState("Restoring video playback");
    try {
      await capture.current?.stop();
      if (generation !== recovery.generation) return;
      recovery.startedAt = performance.now();
      capture.current = null;
      player?.pause();
      // The proxy can refresh a signed stream behind the existing source ID.
      // Remount that source first; extraction is needed only if it no longer
      // loads. This keeps the common recovery under a browser load cycle.
      let next = mediaSource;
      if (recovery.attempts > 1) {
        if (!mediaSource.webpage_url) {
          recovery.attempts = 3;
          throw new Error("Paste the video URL to reload playback");
        }
        next = await api<MediaSourceInfo>("/api/v2/media-sources", {
            method: "POST",
            body: JSON.stringify({ url: mediaSource.webpage_url }),
        });
      }
      if (generation !== recovery.generation) return;
      if (!recovery.resume) {
        recovery.inFlight = false;
        return;
      }
      setMediaResumeAt(position);
      setMediaPosition(position);
      if (next.id !== mediaSource.id) {
        setMediaSource(next);
        rememberVideoSource(session.id, next);
      }
      setMediaFailed(false);
      setMediaPlayerGeneration((current) => current + 1);
    } catch (caught) {
      if (generation !== recovery.generation) return;
      recovery.inFlight = false;
      recovery.resume = false;
      recovery.resuming = false;
      if (recovery.attempts < 3 && !recovery.operatorPaused) {
        window.setTimeout(() => void recoverVideoPlayback(), 1000 * recovery.attempts);
        return;
      }
      setListening(false);
      setMediaFailed(true);
      setPipelineState("Video playback needs attention");
      setError(caught instanceof Error ? caught.message : "The video could not resume");
    }
  }

  async function resumeRecoveredVideo(player: HTMLMediaElement) {
    const recovery = videoRecovery.current;
    if (!recovery.inFlight || !recovery.resume || recovery.resuming) return;
    recovery.resuming = true;
    const generation = recovery.generation;
    try {
      const resumed = await beginListening(false, player, () =>
        recovery.resume && !recovery.operatorPaused && recovery.generation === generation,
      );
      if (generation !== recovery.generation) return;
      if (!resumed) {
        setListening(false);
        setPipelineState("Video paused");
      }
      else recovery.attempts = 0;
    } finally {
      if (generation === recovery.generation) {
        recovery.resume = false;
        recovery.resuming = false;
        recovery.inFlight = false;
      }
    }
  }

  useEffect(() => {
    if (!listening || !mediaSource) return;
    const timer = window.setInterval(() => {
      const player = videoElement.current;
      const recovery = videoRecovery.current;
      if (recovery.inFlight) {
        if (recovery.startedAt > 0
            && performance.now() - recovery.startedAt > (recovery.attempts === 1 ? 20_000 : 60_000)) {
          recovery.inFlight = false;
          recovery.resume = false;
          recovery.resuming = false;
          void recoverVideoPlayback();
        }
        return;
      }
      if (!player || player.ended) return;
      const now = performance.now();
      if (Math.abs(player.currentTime - recovery.lastPosition) > 0.05) {
        recovery.lastPosition = player.currentTime;
        recovery.lastProgressAt = now;
        return;
      }
      const bufferedEnd = bufferedEndAt(player);
      if (bufferedEnd > recovery.lastBufferedEnd + 0.05) {
        recovery.lastBufferedEnd = bufferedEnd;
        recovery.lastBufferProgressAt = now;
      }
      // Slow buffering is not a failure: remounting the element discards its
      // buffer and starts the download again. Recover only when the element
      // is broken, paused behind our back, has stopped receiving data, or
      // holds data it is not playing.
      const stillFetching =
        !player.paused &&
        !player.error &&
        player.networkState !== HTMLMediaElement.NETWORK_NO_SOURCE &&
        bufferedEnd - player.currentTime < 3 &&
        now - recovery.lastBufferProgressAt < 15_000;
      if (
        recovery.lastProgressAt > 0 &&
        now - recovery.lastProgressAt > 8000 &&
        !stillFetching
      ) {
        void recoverVideoPlayback();
      }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [listening, mediaSource]);

  async function toggleListening() {
    if (!session) return;
    if (listening) {
      videoRecovery.current.operatorPaused = true;
      videoRecovery.current.resume = false;
      videoRecovery.current.generation += 1;
      videoRecovery.current.inFlight = false;
      videoRecovery.current.resuming = false;
      const resumeAt = videoElement.current?.currentTime;
      videoElement.current?.pause();
      const stoppingCapture = capture.current;
      capture.current = null;
      setListening(false);
      setResolvingBoundary(false);
      setPipelineState("Pausing");
      setBusy(true);
      try {
        await stoppingCapture?.stop();
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : "Could not finish the audio tail");
      } finally {
        setBusy(false);
      }
      if (typeof resumeAt === "number" && Number.isFinite(resumeAt)) {
        setMediaResumeAt(resumeAt);
        setMediaPosition(resumeAt);
        setMediaPlayerGeneration((current) => current + 1);
      }
      setPipelineState("Paused");
      return;
    }
    await beginListening(false);
  }

  async function handleVideoEnded() {
    videoRecovery.current.operatorPaused = true;
    videoRecovery.current.resume = false;
    videoRecovery.current.generation += 1;
    if (!listening) return;
    const endingCapture = capture.current;
    capture.current = null;
    setListening(false);
    setResolvingBoundary(false);
    if (!endingCapture) {
      setPipelineState("Video finished");
      return;
    }
    setBusy(true);
    try {
      await endingCapture.stop();
      setMediaResumeAt(0);
      setMediaPosition(0);
      setMediaPlayerGeneration((current) => current + 1);
      setPipelineState("Video finished");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not finish video capture");
    } finally {
      setBusy(false);
    }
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
      videoRecovery.current.operatorPaused = true;
      videoRecovery.current.resume = false;
      videoRecovery.current.generation += 1;
      videoElement.current?.pause();
      await capture.current?.stop();
      capture.current = null;
      setListening(false);
      setResolvingBoundary(false);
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
      if (mediaSource) {
        await api(`/api/v2/media-sources/${mediaSource.id}`, {
          method: "DELETE",
        }).catch(() => undefined);
      }
      eventConnection.current?.close();
      setSession(null);
      setSegments([]);
      setSourcePresentations({});
      dispatchLiveTranscript({ type: "reset" });
      setActiveView("studio");
      setSelectedSegmentId(null);
      reviewerChoseTab.current = false;
      setPipelineState("Preflight");
      setPipelineIssues({});
      setCaptureConflict(null);
      setMediaSource(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not delete session");
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    if (!session || session.status === "ended" || !advancedEnabled) {
      setSpeechStatus(null);
      return;
    }
    let cancelled = false;
    const poll = () =>
      api<SpeechStatus>(`/api/v2/sessions/${session.id}/speech`)
        .then((status) => {
          if (!cancelled) setSpeechStatus(status);
        })
        .catch(() => undefined);
    void poll();
    const timer = window.setInterval(poll, 2_000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [session?.id, session?.status, advancedEnabled]);

  async function updateSpokenLocales(spoken_locales: TargetLocale[]) {
    if (!session) return;
    try {
      const updated = await api<LiveSession>(
        `/api/v2/sessions/${session.id}/publication`,
        { method: "PATCH", body: JSON.stringify({ spoken_locales }) },
      );
      setSession((current) =>
        current ? { ...updated, audience_token: current.audience_token } : updated,
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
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
      setSourcePresentations((current) => ({
        ...current,
        [created.id]: sourcePresentationFromSegment(created),
      }));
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
            ? resolvingBoundary
              ? t("Listening continuously · checking the next words")
              : t("Listening")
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
          <SignalMeter ref={headerSignalMeter} label={t("Audio peak")} />
        </div>
        {mediaSource ? (
          <div className="toolbar-media-source">
            <span>{t("Test video")}</span>
            <strong title={mediaSource.title}>{mediaSource.title}</strong>
          </div>
        ) : (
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
        )}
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
            aria-pressed={listening}
            className={`button button--live ${
              listening ? "is-live" : ""
            }`}
            disabled={!listening && (busy || !sessionModelsReady)}
            onClick={toggleListening}
            type="button"
          >
            <i />
            {listening
              ? t("Pause live")
              : sessionModelsReady
                ? t(session.status === "live" ? "Resume live" : "Go live")
                : t("Starting services")}
          </button>
          <button className="button button--quiet moment-flag" type="button" aria-label={t("Flag this moment")} title={t(flaggedAt ? "Moment flagged" : "Flag this moment")}
            onClick={() => {
              void api(`/api/v2/sessions/${session.id}/flags`, { method: "POST", body: JSON.stringify({ segment_id: selectedSegmentId && selectedSegmentId !== LIVE_CAPTION_TAB_ID ? selectedSegmentId : undefined }) })
                .then(() => setFlaggedAt(Date.now())).catch((caught) => setError(String(caught)));
            }}><Icon name={flaggedAt ? "check" : "review"} /></button>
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
          <p>{t("Enter the studio password you set on this computer.")}</p>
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
                  {readiness?.ready && cpuSelected && usesDeepL
                    ? t("Whisper Small runs locally after pauses. DeepL translates the text. No second speech check.")
                    : readiness?.ready
                    ? t("Speech, translation, and references are available.")
                    : readiness?.warnings[0]
                      ? translateRuntimeText(readiness.warnings[0], t)
                      : t("Checking local services…")}
                </span>
              </div>
              {cpuSelected && <small>{t("Publication policy")} · {setup.review_policy === "review_all"
                ? t("Review every caption") : t("Auto ordinary speech")}</small>}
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
                  {t("Capture source")}
                  <select
                    value={setup.capture_source}
                    onChange={(event) =>
                      setSetup({
                        ...setup,
                        capture_source: event.target.value as CaptureSource,
                      })
                    }
                  >
                    <option value="device">{t("Microphone or mixer")}</option>
                    <option value="video_url">{t("Online video URL")}</option>
                  </select>
                </label>
                {setup.capture_source === "device" ? (
                  <>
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
                  </>
                ) : (
                  <label className="span-full video-url-field">
                    {t("Video URL")}
                    <input
                      dir="ltr"
                      placeholder="https://www.youtube.com/watch?v=…"
                      required
                      type="url"
                      value={setup.video_url}
                      onChange={(event) =>
                        setSetup({ ...setup, video_url: event.target.value })
                      }
                    />
                    <small>
                      {t("The video plays here in real time and uses the complete live caption pipeline.")}
                    </small>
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

              {setup.capture_source === "device" ? (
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
                <SignalMeter ref={testSignalMeter} label={t("Audio peak")} />
                <button className="button button--quiet" type="button" onClick={toggleInputTest}>
                  {testingInput ? t("Stop test") : t("Test signal")}
                </button>
                <button className="text-button" type="button" onClick={refreshInputs}>
                  {t("Refresh inputs")}
                </button>
              </div>
              ) : (
                <div className="video-source-note">
                  <Icon name="play" />
                  <div>
                    <strong>{t("Real-time test playback")}</strong>
                    <span>{t("Nothing is downloaded or saved; playback audio is streamed through live capture.")}</span>
                  </div>
                </div>
              )}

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
                        onChange={(event) => {
                          const asr_engine = event.target.value as AsrEngine;
                          setDefaultsSaved(false);
                          setSetup({
                            ...setup,
                            asr_engine,
                            mode: asr_engine === "speechmatics" ? "cloud_allowed" : setup.mode,
                          });
                        }}
                      >
                        {cpuSpeech?.available && <option value="whisper_cpu">Whisper Small (CPU)</option>}
                        <option
                          value="adaptive"
                          disabled={
                            !readiness?.nemotron_asr?.available ||
                            !(readiness?.cohere_asr.available || readiness?.cohere_asr.configured)
                          }
                        >
                          {t("Verified (recommended)")}
                        </option>
                        <option
                          value="nemotron"
                          disabled={!readiness?.nemotron_asr?.available}
                        >
                          {t("Fast local")}
                        </option>
                        <option
                          value="speechmatics"
                          disabled={!readiness?.asr_engines?.speechmatics?.available}
                        >
                          {t("Speechmatics cloud")}
                          {!readiness?.asr_engines?.speechmatics?.available
                            ? ` — ${t("not configured")}`
                            : ""}
                        </option>
                      </select>
                      <small>
                        {setup.asr_engine === "adaptive" && !readiness?.cohere_asr.configured
                          ? t("Cohere is not installed, so Verified mode cannot start.")
                          : readiness?.asr_engines?.[setup.asr_engine]?.reason ?? null}
                      </small>
                    </label>
                    <label>
                      {t("Translation model")}
                      <select
                        value={setup.translation_engine}
                        onChange={(event) => {
                          const translation_engine = event.target.value as TranslationEngine;
                          setDefaultsSaved(false);
                          setSetup({
                            ...setup,
                            translation_engine,
                            mode: translation_engine === "local" ? setup.mode : "cloud_allowed",
                          });
                        }}
                      >
                        {([
                          ["auto", "Automatic (recommended)"],
                          ["deepl", "DeepL API"],
                          ["local", "Hy-MT2 local"],
                          ["microsoft", "Microsoft Translator API"],
                          ["google", "Google Translate API"],
                          ["libretranslate", "LibreTranslate API"],
                          ["smartcat", "Smartcat API"],
                        ] as [TranslationEngine, string][]).map(([value, label]) => (
                          <option
                            key={value}
                            value={value}
                            disabled={!readiness?.translation_engines?.[value]?.available}
                          >
                            {t(label)}
                            {!readiness?.translation_engines?.[value]?.available
                              ? ` — ${t("not configured")}`
                              : ""}
                          </option>
                        ))}
                      </select>
                      {readiness?.translation_engines?.[setup.translation_engine]?.reason && (
                        <small>{readiness.translation_engines[setup.translation_engine].reason}</small>
                      )}
                    </label>
                    <label>
                      {t("Processing location")}
                      <select
                        value={setup.mode}
                        onChange={(event) =>
                          setSetup({ ...setup, mode: event.target.value as LiveMode })
                        }
                      >
                        <option value="local_only">{t("Local only")}</option>
                        <option value="cloud_allowed">{t("Allow selected cloud APIs")}</option>
                      </select>
                      <small>{t("Cloud providers receive the audio or text needed for their task.")}</small>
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
                    <fieldset className="target-language-field spoken-translation-field span-2">
                      <legend>{t("Spoken translation")}</legend>
                      <div>
                        {setup.target_locales.map((locale) => {
                          const checked = setup.spoken_locales.includes(locale);
                          return (
                            <label key={locale}>
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() =>
                                  setSetup({
                                    ...setup,
                                    spoken_locales: checked
                                      ? setup.spoken_locales.filter((value) => value !== locale)
                                      : (readiness?.tts?.max_languages ?? 2) < 2
                                        ? [locale]
                                        : [...setup.spoken_locales, locale],
                                  })
                                }
                              />
                              <span>{locale === "en" ? t("Speak English") : t("Speak German")}</span>
                            </label>
                          );
                        })}
                      </div>
                      <div className="spoken-voice-row">
                        <select
                          aria-label={t("Voice")}
                          value={setup.speech_voice}
                          onChange={(event) =>
                            setSetup({ ...setup, speech_voice: event.target.value as SetupState["speech_voice"] })
                          }
                        >
                          <option value="speaker">{t("Speaker's own voice, learned live")}</option>
                          <option value="neutral">{t("Neutral AI voice")}</option>
                        </select>
                      </div>
                      {setup.speech_voice === "speaker" && (
                        <label className="spoken-voice-consent">
                          <input
                            type="checkbox"
                            checked={setup.voice_consent}
                            onChange={(event) => setSetup({ ...setup, voice_consent: event.target.checked })}
                          />
                          <span>
                            {t("The speaker agreed that his voice is learned from this session's audio to speak the translation (local, non-commercial use).")}
                          </span>
                        </label>
                      )}
                      <small>
                        {readiness?.tts && !readiness.tts.configured && !readiness.tts.available
                          ? t("The voice engine is not installed on this computer; captions run without speech.")
                          : t("Phones can listen to the published translation. Speech follows the captions and never delays them.")}
                        {(readiness?.tts?.max_languages ?? 2) < 2 &&
                          ` ${t("This computer speaks one language at a time.")}`}
                      </small>
                    </fieldset>
                  </div>
                  <div className="advanced-default-actions">
                    <button
                      className="button button--quiet"
                      type="button"
                      onClick={() => {
                        localStorage.setItem(modelDefaultsKey, JSON.stringify({
                          asr_engine: setup.asr_engine,
                          translation_engine: setup.translation_engine,
                          mode: setup.mode,
                        }));
                        setDefaultsSaved(true);
                      }}
                    >
                      {t("Set selected models as default")}
                    </button>
                    <button
                      className="button button--quiet"
                      type="button"
                      onClick={() => {
                        try {
                          localStorage.removeItem(modelDefaultsKey);
                        } catch {
                          // Storage may be unavailable; the reset still applies now.
                        }
                        setSetup({
                          ...setup,
                          asr_engine: baseSetup.asr_engine,
                          translation_engine: baseSetup.translation_engine,
                          mode: baseSetup.mode,
                        });
                        setDefaultsSaved(false);
                      }}
                    >
                      {t("Use recommended defaults")}
                    </button>
                    {defaultsSaved && <small role="status">{t("Default models saved on this device")}</small>}
                  </div>
                  <div className="readiness-list">
                    <EngineRow
                      label={t("Live transcription")}
                      detail={cpuSelected ? "Whisper Small (CPU)" : readiness?.nemotron_asr?.model ?? readiness?.local_asr.model ?? "Nemotron"}
                      available={Boolean(cpuSelected ? cpuSpeech?.available : readiness?.nemotron_asr?.available || readiness?.local_asr.available)}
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
                      detail={usesDeepL
                        ? "DeepL" : readiness?.translation_engines?.[setup.translation_engine]?.model ?? "Hy-MT2 1.8B"}
                      available={Boolean(readiness?.translation_engines?.[setup.translation_engine]?.available)}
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

            {mediaSource && session.status !== "ended" && (
              <section className={`video-test-player ${listening ? "is-live" : ""}`}>
                <header>
                  <div>
                    <p className="eyebrow">{t("Test video")}</p>
                    <h2>{mediaSource.title}</h2>
                    <span>
                      {[mediaSource.uploader, mediaSource.duration_seconds
                        ? formatMediaDuration(mediaSource.duration_seconds)
                        : null]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  </div>
                  <div className="video-test-player__status" role="status">
                    <i />
                    {listening
                      ? videoRecovery.current.inFlight
                        ? t("Restoring video playback")
                        : t("Playing through the live pipeline")
                      : t("Choose a starting point, then press Go live")}
                  </div>
                  {listening && (
                    <button
                      aria-pressed={videoSoundMuted}
                      className="button button--quiet"
                      onClick={() => {
                        const muted = !videoSoundMutedRef.current;
                        videoSoundMutedRef.current = muted;
                        setVideoSoundMuted(muted);
                        capture.current?.setMonitorMuted?.(muted);
                      }}
                      title={t("Mute here, not the browser tab: a muted tab stops capture in the background")}
                      type="button"
                    >
                      {videoSoundMuted ? t("Unmute video sound") : t("Mute video sound")}
                    </button>
                  )}
                </header>
                {createElement("audio", {
                  "data-source-id": mediaSource?.id,
                  key: `${mediaSource.id}-${mediaPlayerGeneration}`,
                  onEnded: () => void handleVideoEnded(),
                  onLoadedMetadata: (event: SyntheticEvent<HTMLMediaElement>) => {
                    if (event.currentTarget !== videoElement.current) return;
                    setMediaFailed(false);
                    const player = event.currentTarget;
                    const resumeAt = Math.min(
                      mediaResumeAt,
                      Number.isFinite(player.duration) ? player.duration : mediaResumeAt,
                    );
                    player.currentTime = resumeAt;
                    setMediaPosition(player.currentTime);
                    if (videoRecovery.current.inFlight && !player.seeking) {
                      void resumeRecoveredVideo(player);
                    }
                  },
                  onSeeked: (event: SyntheticEvent<HTMLMediaElement>) => {
                    if (event.currentTarget !== videoElement.current) return;
                    if (videoRecovery.current.inFlight) {
                      void resumeRecoveredVideo(event.currentTarget);
                    }
                  },
                  onTimeUpdate: (event: SyntheticEvent<HTMLMediaElement>) =>
                    setMediaPosition(event.currentTarget.currentTime),
                  onError: (event: SyntheticEvent<HTMLMediaElement>) => {
                    if (event.currentTarget !== videoElement.current) return;
                    if (videoRecovery.current.operatorPaused) return;
                    if (videoRecovery.current.inFlight) {
                      videoRecovery.current.inFlight = false;
                      videoRecovery.current.resume = false;
                      videoRecovery.current.resuming = false;
                      videoRecovery.current.generation += 1;
                      void recoverVideoPlayback();
                      return;
                    } else if (listening) {
                      void recoverVideoPlayback();
                      return;
                    }
                    setMediaFailed(true);
                    setError("The video could not play. Reload the video link and try again.");
                  },
                  playsInline: true,
                  preload: "metadata",
                  ref: videoElement,
                  src: mediaSource.audio_url ?? mediaSource.content_url,
                })}
                {mediaFailed && !listening && (
                  <div className="video-test-player__recovery">
                    {!mediaSource.webpage_url && (
                      <input
                        aria-label={t("Video URL")}
                        onChange={(event) => setSetup((current) => ({ ...current, video_url: event.target.value }))}
                        placeholder={t("Paste video URL")}
                        type="url"
                        value={setup.video_url}
                      />
                    )}
                    <button type="button" disabled={busy} onClick={() => void reloadVideo()}>
                      {t("Reload video")}
                    </button>
                  </div>
                )}
                <VideoScrubber
                  clock={mediaClock}
                  disabled={listening}
                  durationSeconds={mediaSource.duration_seconds}
                  onSeek={(position) => {
                    setMediaPosition(position);
                    setMediaResumeAt(position);
                    if (videoElement.current) {
                      videoElement.current.currentTime = position;
                    }
                  }}
                />
                {listening && (
                  <small>{t("Pause from the live toolbar before seeking in the video.")}</small>
                )}
              </section>
            )}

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
                  segments={presentedPendingQueue}
                  selectedId={selectedSegmentId}
                />
                {selectedPending && selectedPresentedPending ? (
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
                        onChange={applyModeratorSegment}
                        onDiscard={removeCaptionFromReview}
                        queuePosition={
                          pendingQueue.findIndex((item) => item.id === selectedPending.id) + 1
                        }
                        segment={selectedPresentedPending}
                        targetLocales={session.target_locales}
                        earlyOutput={session.caption_delivery === "early"}
                        outputs={outputsBySegment.get(selectedPending.id) ?? noOutputs}
                      />
                    </div>
                  </div>
                ) : (
                  <div className="active-review unified-review-surface">
                    <article className="segment-card segment-card--live-only">
                      <section className="review-field review-field--arabic">
                        <header>
                          <span>{t("Arabic")}</span>
                          {checkpointState && listening && <small role="status">{t(checkpointState)}</small>}
                        </header>
                        <UnifiedArabicFlow
                          listening={listening}
                          resolvingBoundary={resolvingBoundary}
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
                      onChange={applyModeratorSegment}
                      onDiscard={removeCaptionFromReview}
                      segment={segment}
                      targetLocales={session.target_locales}
                      earlyOutput={session.caption_delivery === "early"}
                      outputs={outputsBySegment.get(segment.id) ?? noOutputs}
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
                      <span>{t("Translation")}<b>{readiness?.local_translation.model ?? "Hy-MT2"}</b></span>
                      <span>{t("Quran")}<b>{(readiness?.references.local_database?.quran_ayahs ?? 0).toLocaleString(uiLanguage)}</b></span>
                      <span>{t("Hadith")}<b>{(readiness?.references.local_database?.hadiths ?? 0).toLocaleString(uiLanguage)}</b></span>
                    </div>
                  </div>
                  <div className="speech-card">
                    <strong>{t("Spoken translation")}</strong>
                    <p>
                      {speechStatus?.voice === "speaker"
                        ? t("Speaking in the speaker's voice")
                        : speechStatus?.capture?.state === "learning"
                          ? t("Neutral AI voice · learning the speaker's voice: {{seconds}} of {{target}} s", {
                              seconds: Math.floor(speechStatus.capture.collected_seconds),
                              target: Math.round(speechStatus.capture.target_seconds),
                            })
                          : t("Neutral AI voice")}
                      {speechStatus && !speechStatus.tts.available && ` · ${t("voice engine not ready")}`}
                    </p>
                    {speechStatus?.capture?.message && <p role="alert">{speechStatus.capture.message}</p>}
                    {session.target_locales.map((locale) => {
                      const spoken = session.spoken_locales?.includes(locale) ?? false;
                      const live = speechStatus?.locales?.[locale];
                      return (
                        <div className="speech-card__row" key={locale}>
                          <span>{locale === "en" ? t("English") : t("German")}</span>
                          <small>
                            {!spoken
                              ? t("Muted")
                              : live
                                ? live.paused
                                  ? t("Paused · voice engine not responding")
                                  : t("{{seconds}} s behind · {{tempo}}× · {{listeners}} listening", {
                                      seconds: live.backlog_seconds.toFixed(1),
                                      tempo: live.tempo.toFixed(2),
                                      listeners: live.listeners,
                                    })
                                : t("Starting")}
                          </small>
                          {spoken && live && live.backlog_seconds > 3 && (
                            <button
                              className="button button--quiet"
                              onClick={() =>
                                void api(`/api/v2/sessions/${session.id}/speech/${locale}/skip`, { method: "POST" })
                                  .catch((caught) => setError(caught instanceof Error ? caught.message : String(caught)))
                              }
                              type="button"
                            >
                              {t("Skip to live")}
                            </button>
                          )}
                          <button
                            aria-pressed={spoken}
                            className="button button--quiet"
                            disabled={session.status === "ending"}
                            onClick={() =>
                              void updateSpokenLocales(
                                spoken
                                  ? (session.spoken_locales ?? []).filter((value) => value !== locale)
                                  : (speechStatus?.tts.max_languages ?? 2) < 2
                                    ? [locale]
                                    : [...(session.spoken_locales ?? []), locale],
                              )
                            }
                            type="button"
                          >
                            {spoken ? t("Mute") : t("Speak")}
                          </button>
                        </div>
                      );
                    })}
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
              <OutputsPanel session={session} currentSeconds={() => capture.current?.sessionSeconds?.() ?? session.audio_sample_cursor / 16000} />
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
