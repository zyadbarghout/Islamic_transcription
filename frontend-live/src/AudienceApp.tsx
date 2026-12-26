import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { connectEvents } from "./api";
import { outputCues, upsertOutput } from "./captionOutputState";
import { buildAudienceCues } from "./audienceCues";
import { LanguageSwitcher, useI18n } from "./i18n";
import { SpeechListen, type VoiceClock } from "./SpeechListen";
import { TypedCaption } from "./SacredText";
import { Icon } from "./StudioShell";
import type {
  LiveEvent,
  CaptionOutput,
  LiveReference,
  LiveSegment,
  LiveSession,
  TargetLocale,
} from "./types";

function upsert(segments: LiveSegment[], incoming: LiveSegment): LiveSegment[] {
  if (!incoming.published) return segments.filter((item) => item.id !== incoming.id);
  const index = segments.findIndex((item) => item.id === incoming.id);
  if (index < 0) return [...segments, incoming];
  if (segments[index].revision > incoming.revision) return segments;
  const next = [...segments];
  next[index] = incoming;
  return next;
}

function centerCueInStream(
  stream: HTMLElement | null,
  cueId: string,
  behavior: ScrollBehavior,
) {
  if (!stream) return;
  const cue = stream.querySelector<HTMLElement>(
    `#audience-cue-${CSS.escape(cueId)}`,
  );
  if (!cue) return;
  const streamRect = stream.getBoundingClientRect();
  const cueRect = cue.getBoundingClientRect();
  const cueTopInsideStream = cueRect.top - streamRect.top + stream.scrollTop;
  const target = Math.max(
    0,
    cueTopInsideStream - (stream.clientHeight - cue.offsetHeight) / 2,
  );
  stream.scrollTo({ top: target, behavior });
}

const PLAYBACK_RATES = [0.75, 1, 1.25, 1.5, 2] as const;

function savedPlaybackRate(): number {
  const stored = Number(window.localStorage.getItem("iltp-caption-pace"));
  return PLAYBACK_RATES.includes(stored as (typeof PLAYBACK_RATES)[number])
    ? stored
    : 1.25;
}

function AudienceCitation({
  reference,
  compact = false,
}: {
  reference: LiveReference;
  compact?: boolean;
}) {
  const { t } = useI18n();
  return (
    <aside
      aria-label={t("Sacred-text citation")}
      className={`audience-citation ${compact ? "is-compact" : ""}`}
    >
      <span className="audience-citation__kind">
        {reference.kind === "quran" ? t("Quran") : t("Hadith")}
      </span>
      <strong>
        <bdi>{reference.reference}</bdi>
      </strong>
    </aside>
  );
}

export function AudienceApp() {
  const { t } = useI18n();
  const query = useMemo(() => new URLSearchParams(window.location.search), []);
  const sessionId = query.get("session");
  const token = query.get("token");
  const [session, setSession] = useState<LiveSession | null>(null);
  const [segments, setSegments] = useState<LiveSegment[]>([]);
  const [outputs, setOutputs] = useState<CaptionOutput[]>([]);
  const [connected, setConnected] = useState(false);
  const [notice, setNotice] = useState("");
  const [fontScale, setFontScale] = useState(1);
  const [language, setLanguage] = useState<TargetLocale>(() => {
    const saved = window.localStorage.getItem("iltp-caption-language");
    if (saved === "en" || saved === "de") return saved;
    return window.navigator.language.toLowerCase().startsWith("de") ? "de" : "en";
  });
  const [contrast, setContrast] = useState(
    window.localStorage.getItem("iltp-contrast") === "high",
  );
  const [reducedMotion, setReducedMotion] = useState(
    window.localStorage.getItem("iltp-reduced-motion") === "true",
  );
  const [playbackRate, setPlaybackRate] = useState(savedPlaybackRate);
  const [error, setError] = useState("");
  const [hydrated, setHydrated] = useState(false);
  const [playbackQueue, setPlaybackQueue] = useState<string[]>([]);
  const [playbackBusy, setPlaybackBusy] = useState(false);
  const [activeCueId, setActiveCueId] = useState<string | null>(null);
  const [selectedCueId, setSelectedCueId] = useState<string | null>(null);
  const [followingLive, setFollowingLive] = useState(true);
  // While the phone plays the spoken translation, the cards follow the voice:
  // the visible card is the one being said. Otherwise the reading pace above.
  const voiceClock = useRef<VoiceClock | null>(null);
  const voiceDurations = useRef(new Map<string, number>());
  const voiceTimers = useRef<number[]>([]);
  const followVoice = useRef<(segmentId: string, seconds: number) => void>(() => undefined);
  const languageRef = useRef(language);
  languageRef.current = language;
  const knownCueIds = useRef(new Set<string>());
  const initializedPlayback = useRef(false);
  const streamRef = useRef<HTMLElement>(null);
  const playbackTimer = useRef<number | null>(null);
  const playbackClock = useRef<{
    baseRemainingMs: number;
    rate: number;
    startedAt: number;
  } | null>(null);

  function finishPlaybackCue() {
    playbackTimer.current = null;
    playbackClock.current = null;
    setPlaybackBusy(false);
  }

  function schedulePlaybackCue(baseRemainingMs: number, rate: number) {
    if (playbackTimer.current !== null) {
      window.clearTimeout(playbackTimer.current);
    }
    playbackClock.current = {
      baseRemainingMs,
      rate,
      startedAt: window.performance.now(),
    };
    playbackTimer.current = window.setTimeout(
      finishPlaybackCue,
      Math.max(80, baseRemainingMs / rate),
    );
  }

  useEffect(() => {
    if (!sessionId || !token) {
      setError("This audience link is incomplete. Scan the QR code shown by the moderator.");
      return;
    }
    const handleAudienceEvent = (event: LiveEvent) => {
      if (event.type === "speech.cue") {
        const clock = voiceClock.current;
        if (clock && event.payload.locale === languageRef.current) {
          const segmentId = String(event.payload.segment_id);
          const seconds = Number(event.payload.seconds) || 0;
          const delay = (Number(event.payload.starts_in) || 0) + clock.bufferedSeconds();
          voiceTimers.current.push(
            window.setTimeout(() => followVoice.current(segmentId, seconds), delay * 1000),
          );
        }
        return;
      }
      if (event.type === "stream.snapshot") {
        if (event.payload.session) setSession(event.payload.session);
        if (event.payload.segments) setSegments(event.payload.segments);
        if (event.payload.outputs) setOutputs(event.payload.outputs);
        setHydrated(true);
        const locales = event.payload.session?.target_locales;
        if (locales?.length) setLanguage((current) => locales.includes(current) ? current : locales[0]);
        return;
      }
      if (event.payload.output) {
        const incoming = event.payload.output;
        setOutputs((current) => upsertOutput(current, incoming));
      }
      if (event.type === "segments.discarded") {
        const discarded = Array.isArray(event.payload.segment_ids)
          ? event.payload.segment_ids.map(String)
          : [];
        setSegments((current) =>
          current.filter((segment) => !discarded.includes(segment.id)),
        );
        setOutputs((current) => current.filter((output) => !discarded.includes(output.segment_id)));
        return;
      }
      if (event.type === "pipeline.degraded") {
        setNotice("Captions are delayed while the venue switches engines.");
      } else if (event.type === "audio.gap") {
        setNotice("A short audio gap was detected. The moderator has been notified.");
      } else if (event.type === "pipeline.recovered") {
        const remaining = Array.isArray(event.payload.remaining_reasons)
          ? event.payload.remaining_reasons
          : [];
        setNotice(
          remaining.length > 0
            ? "Captions are still delayed while the venue recovers."
            : "",
        );
      } else if (event.type === "session.ended") {
        setNotice("This live session has ended.");
        setSession((current) => (current ? { ...current, status: "ended" } : current));
      } else if (event.type === "session.output_settings_changed") {
        setNotice(event.payload.session?.output_paused ? "Output paused" : "");
        const changed = event.payload.session;
        if (changed) setSession((current) => (current ? { ...current, ...changed } : current));
      }
      if (event.payload.segment) {
        setSegments((current) => upsert(current, event.payload.segment!));
      }
    };
    const connection = connectEvents(
      sessionId,
      "audience",
      token,
      handleAudienceEvent,
      setConnected,
      setError,
    );
    return () => {
      connection.close();
    };
  }, [sessionId, token]);

  useEffect(() => {
    window.localStorage.setItem("iltp-contrast", contrast ? "high" : "normal");
  }, [contrast]);

  useEffect(() => {
    window.localStorage.setItem("iltp-caption-language", language);
  }, [language]);

  useEffect(() => {
    window.localStorage.setItem(
      "iltp-reduced-motion",
      reducedMotion ? "true" : "false",
    );
  }, [reducedMotion]);

  useEffect(() => {
    window.localStorage.setItem("iltp-caption-pace", String(playbackRate));
    const clock = playbackClock.current;
    if (!playbackBusy || !clock) return;
    const elapsedBaseMs =
      (window.performance.now() - clock.startedAt) * clock.rate;
    schedulePlaybackCue(
      Math.max(0, clock.baseRemainingMs - elapsedBaseMs),
      playbackRate,
    );
  }, [playbackRate]);

  const ordered = useMemo(
    () =>
      segments
        .filter((segment) => segment.published)
        .sort(
          (left, right) =>
            (left.semantic_sequence ?? 0) - (right.semantic_sequence ?? 0) || left.start_seconds - right.start_seconds,
        ),
    [segments],
  );
  const cues = useMemo(
    () =>
      session?.caption_delivery === "early"
        ? outputCues(outputs, language)
        : ordered.flatMap((segment) => buildAudienceCues(segment, session?.target_locales ?? ["en", "de"])),
    [ordered, session?.target_locales, session?.caption_delivery, outputs, language],
  );
  const cueById = useMemo(
    () => new Map(cues.map((cue) => [cue.id, cue])),
    [cues],
  );
  followVoice.current = (segmentId, seconds) => {
    const spoken = cues.filter((cue) => cue.segmentId === segmentId);
    if (!spoken.length) return;
    // The caption's cards share its spoken time like they share reading time.
    const total = spoken.reduce((sum, cue) => sum + cue.durationMs, 0) || 1;
    voiceDurations.current = new Map(
      spoken.map((cue) => [cue.id, (seconds * 1000 * cue.durationMs) / total]),
    );
    spoken.forEach((cue) => knownCueIds.current.add(cue.id));
    if (playbackTimer.current !== null) window.clearTimeout(playbackTimer.current);
    playbackTimer.current = null;
    playbackClock.current = null;
    setPlaybackQueue(spoken.map((cue) => cue.id));
    setPlaybackBusy(false);
  };

  function changeVoice(clock: VoiceClock | null) {
    voiceClock.current = clock;
    if (clock) return;
    voiceTimers.current.forEach((timer) => window.clearTimeout(timer));
    voiceTimers.current = [];
    voiceDurations.current.clear();
  }
  const queuedCueIds = useMemo(
    () => new Set(playbackQueue),
    [playbackQueue],
  );

  useEffect(() => {
    if (!hydrated) return;
    if (!initializedPlayback.current) {
      initializedPlayback.current = true;
      const ids = cues.map((cue) => cue.id);
      knownCueIds.current = new Set(ids);
      const newest = ids.at(-1) ?? null;
      setActiveCueId(newest);
      setSelectedCueId(newest);
      return;
    }
    const ids = cues.map((cue) => cue.id);
    const incoming = ids.filter((id) => !knownCueIds.current.has(id));
    if (!incoming.length) return;
    if (voiceClock.current) {
      // The voice moves the cards; a new caption waits until it is spoken.
      incoming.forEach((id) => knownCueIds.current.add(id));
      return;
    }
    // A caption approved after later ones went out lands in the history at its
    // place in the sermon. Replaying it as the live caption would jump the
    // reader back mid-speech.
    const lastKnown = ids.reduce(
      (last, id, index) => (knownCueIds.current.has(id) ? index : last),
      -1,
    );
    incoming.forEach((id) => knownCueIds.current.add(id));
    const live = incoming.filter((id) => ids.indexOf(id) > lastKnown);
    if (live.length) setPlaybackQueue((current) => [...current, ...live]);
  }, [cues, hydrated]);

  useEffect(() => {
    if (playbackBusy || playbackQueue.length === 0) return;
    const nextId = playbackQueue[0];
    const cue = cueById.get(nextId);
    if (!cue) {
      setPlaybackQueue((current) => current.slice(1));
      return;
    }
    setPlaybackQueue((current) => current.slice(1));
    setActiveCueId(nextId);
    if (followingLive) setSelectedCueId(nextId);
    setPlaybackBusy(true);
    const spokenMs = voiceDurations.current.get(nextId);
    schedulePlaybackCue(spokenMs ?? cue.durationMs, spokenMs === undefined ? playbackRate : 1);
  }, [cueById, followingLive, playbackBusy, playbackQueue, playbackRate]);

  useEffect(
    () => () => {
      if (playbackTimer.current !== null) {
        window.clearTimeout(playbackTimer.current);
      }
      playbackClock.current = null;
    },
    [],
  );

  useEffect(() => {
    if (!followingLive || !activeCueId) return;
    centerCueInStream(
      streamRef.current,
      activeCueId,
      reducedMotion ? "auto" : "smooth",
    );
  }, [activeCueId, followingLive, reducedMotion]);

  function selectNearestCue() {
    const stream = streamRef.current;
    if (!stream) return;
    const center = stream.getBoundingClientRect().top + stream.clientHeight / 2;
    const nearest = Array.from(
      stream.querySelectorAll<HTMLElement>("[data-cue-id]"),
    ).reduce<{ id: string; distance: number } | null>((current, node) => {
      const rect = node.getBoundingClientRect();
      const candidate = {
        id: node.dataset.cueId ?? "",
        distance: Math.abs(rect.top + rect.height / 2 - center),
      };
      return !current || candidate.distance < current.distance
        ? candidate
        : current;
    }, null);
    if (nearest?.id) setSelectedCueId(nearest.id);
  }

  function pauseFollowing() {
    setFollowingLive(false);
    window.requestAnimationFrame(selectNearestCue);
  }

  function returnToLive() {
    setFollowingLive(true);
    setSelectedCueId(activeCueId);
  }

  function viewNewestCaption() {
    const newest = cues.at(-1)?.id;
    if (!newest) return;
    setFollowingLive(false);
    setSelectedCueId(newest);
    window.requestAnimationFrame(() => {
      centerCueInStream(
        streamRef.current,
        newest,
        reducedMotion ? "auto" : "smooth",
      );
    });
  }

  if (error) {
    return (
      <main className="audience-error">
        <LanguageSwitcher />
        <div className="brand-mark" lang="ar">ب</div>
        <h1>{t("Unable to join")}</h1>
        <p dir="auto">{t(error)}</p>
      </main>
    );
  }

  return (
    <div
      className={`audience-app ${contrast ? "high-contrast" : ""} ${reducedMotion ? "reduce-motion" : ""}`}
      style={{ "--caption-scale": fontScale } as CSSProperties}
    >
      <header className="audience-header">
        <div className="audience-brand">
          <span className="brand-mark" lang="ar">ب</span>
          <div>
            <strong dir="auto">{session?.title ?? t("Live captions")}</strong>
            <small dir="auto">{session?.speaker ?? t("Joining venue…")}</small>
          </div>
        </div>
        <div className="audience-controls">
          <span className={`connection-pill ${connected ? "is-connected" : ""}`}>
            <i /> {connected ? t("Live") : t("Reconnecting")}
          </span>
          {session && session.target_locales.length > 1 && (
            <div className="language-switcher" aria-label={t("Caption language")} dir="ltr">
              {session.target_locales.map((locale) => (
                <button
                  aria-pressed={language === locale}
                  key={locale}
                  lang={locale}
                  onClick={() => setLanguage(locale)}
                >
                  {locale === "en" ? t("English") : t("German")}
                </button>
              ))}
            </div>
          )}
          <details className="audience-settings">
            <summary aria-label={t("Display settings")}>
              <Icon name="settings" />
            </summary>
            <div>
              <strong>{t("Display settings")}</strong>
              <label>
                <span>{t("Interface language")}</span>
                <LanguageSwitcher compact />
              </label>
              <div className="audience-setting-row">
                <span>{t("Caption size")}</span>
                <div>
                  <button
                    aria-label={t("Decrease caption size")}
                    onClick={() => setFontScale((value) => Math.max(0.8, value - 0.1))}
                    type="button"
                  >
                    A−
                  </button>
                  <button
                    aria-label={t("Increase caption size")}
                    onClick={() => setFontScale((value) => Math.min(1.5, value + 0.1))}
                    type="button"
                  >
                    A+
                  </button>
                </div>
              </div>
              <div className="audience-pace-setting">
                <span>{t("Caption pace")}</span>
                <div
                  aria-label={t("Caption pace")}
                  className="audience-pace-options"
                  role="group"
                >
                  {PLAYBACK_RATES.map((rate) => (
                    <button
                      aria-pressed={playbackRate === rate}
                      key={rate}
                      onClick={() => setPlaybackRate(rate)}
                      type="button"
                    >
                      {rate}×
                    </button>
                  ))}
                </div>
                <small>{t("Controls how quickly focus advances. All captions remain available in the stream.")}</small>
              </div>
              <button
                aria-pressed={contrast}
                onClick={() => setContrast((value) => !value)}
                type="button"
              >
                {t("High contrast")}
              </button>
              <button
                aria-pressed={reducedMotion}
                onClick={() => setReducedMotion((value) => !value)}
                type="button"
              >
                {t("Reduce motion")}
              </button>
            </div>
          </details>
        </div>
      </header>

      {notice && <div className="audience-notice" role="status">{t(notice)}</div>}

      {session && sessionId && token && session.spoken_locales?.includes(language) && (
        <SpeechListen
          ended={session.status === "ended"}
          locale={language}
          onVoiceChange={changeVoice}
          sessionId={sessionId}
          title={session.title}
          token={token}
        />
      )}

      <div className="audience-playback-status">
        {playbackQueue.length > 0 && (
          <button
            aria-label={t("View newest caption")}
            className="audience-queue-status"
            onClick={viewNewestCaption}
            type="button"
          >
            {t("{{count}} captions queued", { count: playbackQueue.length })}
            <span aria-hidden="true">→</span>
          </button>
        )}
        {!followingLive && (
          <button className="audience-return-live" onClick={returnToLive} type="button">
            <Icon name="live" /> {t("Return to live")}
          </button>
        )}
      </div>

      <main
        className="caption-stage audience-caption-stream"
        onKeyDown={(event) => {
          if (["ArrowDown", "ArrowUp", "PageDown", "PageUp", "Home", "End"].includes(event.key)) {
            pauseFollowing();
          }
        }}
        onPointerDown={pauseFollowing}
        onScroll={() => {
          if (!followingLive) window.requestAnimationFrame(selectNearestCue);
        }}
        onTouchStart={pauseFollowing}
        onWheel={pauseFollowing}
        ref={streamRef}
        tabIndex={0}
      >
        {cues.length > 0 ? (
          cues.map((cue) => {
            const queued = queuedCueIds.has(cue.id);
            return (
              <article
                className={`audience-caption ${
                  (followingLive ? activeCueId : selectedCueId) === cue.id
                    ? "is-focused"
                    : "is-unfocused"
                } ${activeCueId === cue.id ? "is-live-cue" : ""} ${
                  queued ? "is-queued" : ""
                }`}
                data-cue-id={cue.id}
                id={`audience-cue-${cue.id}`}
                key={cue.id}
                onClick={() => {
                  setFollowingLive(false);
                  setSelectedCueId(cue.id);
                }}
              >
                {queued && (
                  <span className="audience-caption__queued">{t("Queued")}</span>
                )}
                <div className="audience-caption__pair">
                  <section className="audience-caption__language audience-caption__translation-pane">
                    <span className="audience-caption__label">
                      {language === "de" ? t("German") : t("English")}
                      {outputs.some((output) => output.segment_id === cue.segmentId && output.locale === language && output.status === "provisional") && <small> · {t("Updating")}</small>}
                      {outputs.some((output) => output.segment_id === cue.segmentId && output.locale === language && output.status === "unverified") && <small className="audience-caption__unsure"> · {t("May contain errors")}</small>}
                    </span>
                    <TypedCaption
                      className="audience-translation"
                      dir="ltr"
                      fallback={cue.translations[language] ?? ""}
                      lang={language}
                      references={cue.references}
                      runs={cue.translationRuns?.[language]}
                    />
                  </section>
                  <section className="audience-caption__language audience-caption__arabic-pane">
                    <span className="audience-caption__label" lang="ar">
                      {t("Arabic source")}
                    </span>
                    <TypedCaption
                      className="audience-arabic"
                      dir="rtl"
                      fallback={cue.arabicText}
                      lang="ar"
                      references={cue.references}
                      runs={cue.arabicRuns}
                    />
                  </section>
                </div>
                {cue.references
                  .filter(
                    (reference) =>
                      reference.accepted || reference.display_verified,
                  )
                  .map((reference) => (
                    <AudienceCitation
                      key={`${reference.kind}:${reference.reference}`}
                      reference={reference}
                    />
                  ))}
              </article>
            );
          })
        ) : (
          <div className="audience-waiting">
            <span className="pulse-ring" />
            <h1>{t("Captions will begin shortly")}</h1>
            <p>
              {t("Only stable, approved {{language}} and Arabic text appears here.", {
                language: language === "de" ? t("German") : t("English"),
              })}
            </p>
          </div>
        )}
      </main>
      <p
        aria-label={
          activeCueId
            ? cueById.get(activeCueId)?.translations[language] ?? ""
            : ""
        }
        aria-live="polite"
        className="sr-only"
      />
      <footer className="audience-footer">
        <small>{t("Automated captions may contain errors. Sacred-text citations are reviewed separately.")}</small>
      </footer>
    </div>
  );
}
