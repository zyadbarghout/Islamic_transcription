import { useEffect, useRef, useState } from "react";
import { useI18n } from "./i18n";
import { Icon } from "./StudioShell";
import type { TargetLocale } from "./types";

const FIRST_RETRY_MS = 1_000;

/** While the voice plays: seconds of audio the phone holds before playing it. */
export interface VoiceClock {
  bufferedSeconds: () => number;
}
const MAX_RETRY_MS = 15_000;

/**
 * One <audio> element playing the endless per-language MP3 stream. It keeps
 * playing with the screen locked; the first play() must come from the tap.
 */
export function SpeechListen({
  sessionId,
  token,
  title,
  locale,
  ended,
  onVoiceChange,
}: {
  sessionId: string;
  token: string;
  title: string;
  locale: TargetLocale;
  ended: boolean;
  /** The voice clock while audio plays; null while stopped or reconnecting. */
  onVoiceChange?: (clock: VoiceClock | null) => void;
}) {
  const { t } = useI18n();
  const audio = useRef<HTMLAudioElement>(null);
  const listeningRef = useRef(false);
  const retry = useRef(FIRST_RETRY_MS);
  const reconnectTimer = useRef<number | null>(null);
  const [listening, setListening] = useState(false);
  const [state, setState] = useState<"connecting" | "playing" | "reconnecting">("connecting");
  const voiceChange = useRef(onVoiceChange);
  voiceChange.current = onVoiceChange;

  useEffect(() => {
    const playing = listening && state === "playing";
    voiceChange.current?.(playing ? {
      bufferedSeconds: () => {
        const element = audio.current;
        if (!element || element.buffered.length === 0) return 0;
        return Math.max(0, element.buffered.end(element.buffered.length - 1) - element.currentTime);
      },
    } : null);
  }, [listening, state]);

  useEffect(() => () => voiceChange.current?.(null), []);
  const languageName = locale === "de" ? t("German") : t("English");

  function clearReconnect() {
    if (reconnectTimer.current !== null) {
      window.clearTimeout(reconnectTimer.current);
      reconnectTimer.current = null;
    }
  }

  function connect(target: TargetLocale) {
    const element = audio.current;
    if (!element) return;
    clearReconnect();
    // A fresh request always starts at the live edge.
    const query = new URLSearchParams({ token, t: String(Date.now()) });
    element.src = `/api/v2/sessions/${encodeURIComponent(sessionId)}/audio/${target}.mp3?${query}`;
    void element.play().catch(() => scheduleReconnect());
  }

  function scheduleReconnect() {
    if (!listeningRef.current || reconnectTimer.current !== null) return;
    if (ended) {
      stop();
      return;
    }
    setState("reconnecting");
    const delay = retry.current + Math.random() * 300;
    retry.current = Math.min(MAX_RETRY_MS, retry.current * 1.7);
    reconnectTimer.current = window.setTimeout(() => {
      reconnectTimer.current = null;
      if (listeningRef.current) connect(locale);
    }, delay);
  }

  function stop() {
    listeningRef.current = false;
    clearReconnect();
    setListening(false);
    const element = audio.current;
    if (element) {
      element.pause();
      element.removeAttribute("src");
      element.load();
    }
    if ("mediaSession" in navigator) navigator.mediaSession.playbackState = "paused";
  }

  function start() {
    listeningRef.current = true;
    retry.current = FIRST_RETRY_MS;
    setListening(true);
    setState("connecting");
    connect(locale);
  }

  useEffect(() => {
    if (!("mediaSession" in navigator)) return;
    navigator.mediaSession.metadata = new MediaMetadata({
      title: `Bayān · ${t("{{language}} translation", { language: languageName })}`,
      artist: title,
      album: t("AI translation voice"),
    });
    navigator.mediaSession.setActionHandler("play", start);
    navigator.mediaSession.setActionHandler("pause", stop);
    navigator.mediaSession.setActionHandler("stop", stop);
  });

  // The stream follows the caption language picker.
  useEffect(() => {
    if (listeningRef.current) {
      setState("connecting");
      connect(locale);
    }
  }, [locale]);

  useEffect(() => {
    if (ended && listeningRef.current && state !== "playing") stop();
  }, [ended, state]);

  useEffect(() => {
    const element = audio.current;
    return () => {
      // Muted or language without speech: close the stream, not just pause it.
      listeningRef.current = false;
      clearReconnect();
      element?.pause();
      element?.removeAttribute("src");
      element?.load();
    };
  }, []);

  return (
    <div className="audience-listen">
      <button
        aria-pressed={listening}
        className="audience-listen__button"
        onClick={() => (listening ? stop() : start())}
        type="button"
      >
        <Icon name={listening ? "close" : "speaker"} />
        {listening
          ? t("Stop listening")
          : t("Listen in {{language}}", { language: languageName })}
      </button>
      <small>
        {listening && state !== "playing"
          ? state === "reconnecting"
            ? t("Reconnecting audio…")
            : t("Connecting audio…")
          : t("AI translation voice")}
      </small>
      <audio
        onEnded={scheduleReconnect}
        onError={() => {
          if (audio.current?.getAttribute("src")) scheduleReconnect();
        }}
        onPlaying={() => {
          clearReconnect();
          retry.current = FIRST_RETRY_MS;
          setState("playing");
          if ("mediaSession" in navigator) navigator.mediaSession.playbackState = "playing";
        }}
        onProgress={() => {
          // Data is flowing again after a stall: keep this connection.
          if (reconnectTimer.current === null) return;
          clearReconnect();
          if (!audio.current?.paused) setState("playing");
        }}
        onStalled={scheduleReconnect}
        preload="none"
        ref={audio}
      />
    </div>
  );
}
