import { useEffect, useMemo, useState } from "react";
import { api, websocketUrl } from "./api";
import { useI18n } from "./i18n";
import type { LiveSession, MediaClockAnchor } from "./types";

function recordingSeconds(value: string): number {
  const parts = value.trim().split(":").map(Number);
  if (!value.trim() || parts.length > 3 || parts.some((part) => !Number.isFinite(part) || part < 0)) throw new Error("Enter a valid time");
  return parts.reduce((total, part) => total * 60 + part, 0);
}

export function OutputsPanel({ session, currentSeconds }: { session: LiveSession; currentSeconds: () => number }) {
  const { t } = useI18n();
  const [token, setToken] = useState("");
  const [language, setLanguage] = useState<string>(session.target_locales[0] ?? "en");
  const [arabic, setArabic] = useState(true);
  const [citation, setCitation] = useState(true);
  const [size, setSize] = useState(46);
  const [margin, setMargin] = useState(4);
  const [background, setBackground] = useState(true);
  const [markers, setMarkers] = useState<MediaClockAnchor[]>([]);
  const [recordingTime, setRecordingTime] = useState("");
  const [clock, setClock] = useState("session");
  const [offset, setOffset] = useState(0);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const base = `/api/v2/sessions/${session.id}`;
  async function createLink(revoke = false) {
    setBusy(true);
    try {
      const result = await api<{ token: string }>(`${base}/output-token?revoke_previous=${revoke}`, { method: "POST" });
      setToken(result.token);
    } catch (caught) { setError(caught instanceof Error ? caught.message : String(caught)); }
    finally { setBusy(false); }
  }
  useEffect(() => {
    let alive = true;
    void api<MediaClockAnchor[]>(`${base}/sync`).then((value) => { if (alive) setMarkers(value); }).catch((caught) => setError(String(caught)));
    void createLink();
    return () => { alive = false; };
  }, [base]);
  const overlayUrl = useMemo(() => {
    const query = new URLSearchParams({ session: session.id, token, language, arabic: arabic ? "1" : "0", citation: citation ? "1" : "0", size: String(size), margin: String(margin), background: background ? "dark" : "none" });
    return `${window.location.origin}/overlay?${query}`;
  }, [session.id, token, language, arabic, citation, size, margin, background]);
  const sources = [...new Set(markers.map((marker) => marker.source_id))];
  async function mark() {
    setError("");
    try {
      const seconds = currentSeconds(); // Capture before the asynchronous request.
      const marker = await api<MediaClockAnchor>(`${base}/sync`, { method: "POST", body: JSON.stringify({
        session_seconds: seconds, media_seconds: recordingSeconds(recordingTime), source_id: "recording", epoch: "recording", kind: "manual",
      }) });
      setMarkers((current) => [...current, marker]);
      setNotice("Sync marker saved");
    } catch (caught) { setError(caught instanceof Error ? caught.message : String(caught)); }
  }
  const subtitleUrl = (locale: string, format: string) => `${base}/subtitles?${new URLSearchParams({ locale, format, clock: clock === "session" ? "session" : "media", source_id: clock, offset_seconds: String(offset) })}`;
  return <div className="outputs-panel">
    {session.caption_delivery === "early" && <p className="muted">{t("Holding stops future updates; text already broadcast remains visible.")}</p>}
    <section>
      <h3>{t("Video overlay")}</h3>
      <p className="muted">{t("Add this URL as a Browser Source in OBS. This link is read-only and expires after 24 hours.")}</p>
      <div className="output-form-grid">
        <label>{t("Caption language")}<select value={language} onChange={(event) => setLanguage(event.target.value)}>
          {session.target_locales.map((locale) => <option key={locale} value={locale}>{t(locale === "en" ? "English" : "German")}</option>)}
          {session.target_locales.length > 1 && <option value="both">{t("English + German")}</option>}
        </select></label>
        <label>{t("Text size")}<input type="number" min={20} max={100} value={size} onChange={(event) => setSize(Number(event.target.value))} /></label>
        <label>{t("Safe margins")} (%)<input type="number" min={0} max={15} value={margin} onChange={(event) => setMargin(Number(event.target.value))} /></label>
      </div>
      <div className="output-checks">
        <label><input type="checkbox" checked={arabic} onChange={(event) => setArabic(event.target.checked)} />{t("Include Arabic")}</label>
        <label><input type="checkbox" checked={citation} onChange={(event) => setCitation(event.target.checked)} />{t("Include citation")}</label>
        <label><input type="checkbox" checked={background} onChange={(event) => setBackground(event.target.checked)} />{t("Dark background")}</label>
      </div>
      {token && <>
        <input aria-label={t("Copy overlay URL")} className="output-url" dir="ltr" value={overlayUrl} readOnly onFocus={(event) => event.target.select()} />
        <div className="output-actions">
          <button className="button button--primary" onClick={() => void navigator.clipboard.writeText(overlayUrl).then(() => setNotice("Copied")).catch((caught) => setError(String(caught)))}>{t("Copy overlay URL")}</button>
          <a className="button button--quiet" href={overlayUrl} target="_blank" rel="noreferrer">{t("Open preview")}</a>
        </div>
        <details><summary>{t("Structured text feed")}</summary>
          <input readOnly dir="ltr" aria-label="JSON" value={`${window.location.origin}${base}/outputs?token=${encodeURIComponent(token)}`} onFocus={(event) => event.target.select()} />
          <input readOnly dir="ltr" aria-label="WebSocket" value={websocketUrl(`${base}/events?role=output&token=${encodeURIComponent(token)}`)} onFocus={(event) => event.target.select()} />
          <p className="muted">{t("Replacing links disconnects existing overlays. Audience and moderator access are unchanged.")}</p>
          <button className="button button--quiet" disabled={busy} onClick={() => void createLink(true)}>{t("Replace output links")}</button>
        </details>
      </>}
    </section>
    <section>
      <h3>{t("Recording alignment")}</h3>
      <p className="muted">{t("Enter the recording time corresponding to this moment. Add another marker later to correct drift. Internal video playback records its own markers.")}</p>
      <div className="output-form-grid">
        <label>{t("Recording time (hh:mm:ss)")}<input dir="ltr" placeholder="00:00:00" value={recordingTime} onChange={(event) => setRecordingTime(event.target.value)} /></label>
        <button className="button button--quiet" onClick={() => void mark()} disabled={!recordingTime.trim()}>{t("Set sync marker")}</button>
      </div>
    </section>
    <section>
      <h3>{t("Timed subtitles")}</h3>
      <div className="output-form-grid">
        <label>{t("Time base")}<select value={clock} onChange={(event) => setClock(event.target.value)}><option value="session">{t("Session audio")}</option>{sources.map((source) => <option key={source} value={source}>{source === "recording" ? t("Recording markers") : source}</option>)}</select></label>
        <label>{t("Offset in seconds")}<input type="number" step="0.1" value={offset} onChange={(event) => setOffset(Number(event.target.value))} /></label>
      </div>
      <div className="subtitle-downloads">{["ar", ...session.target_locales].map((locale) => <div key={locale}><strong>{t(locale === "ar" ? "Arabic" : locale === "en" ? "English" : "German")}</strong>{["srt", "vtt"].map((format) => <a key={format} className="button button--quiet" href={subtitleUrl(locale, format)} download>{format.toUpperCase()}</a>)}</div>)}</div>
      <p className="muted">{t("Exports use speech time, not publication time. Timing remains approximate at caption level. Live overlays always trail the spoken audio.")}</p>
    </section>
    {notice && <p role="status">{t(notice)}</p>}
    {error && <p className="error" role="alert">{t(error)}</p>}
  </div>;
}
