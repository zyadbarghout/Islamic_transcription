import { useState, type FormEvent } from "react";
import { api } from "./api";
import { useI18n } from "./i18n";
import type { VoiceCaptureStatus } from "./types";
import { DEFAULT_CONSENT, DEFAULT_USE } from "./VoiceProfiles";

/**
 * Clone the speaker's voice from this session's live audio. Nothing is kept
 * until the moderator confirms the speaker's consent; then ~25 s of his
 * clear speech become a voice profile and speech switches to it.
 */
export function LiveVoiceCapture({
  sessionId,
  status,
  disabled,
  onError,
}: {
  sessionId: string;
  status?: VoiceCaptureStatus;
  disabled: boolean;
  onError: (message: string) => void;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [speakerName, setSpeakerName] = useState("");
  const [recordedBy, setRecordedBy] = useState("");
  const [accepted, setAccepted] = useState(false);
  const [busy, setBusy] = useState(false);
  const state = status?.state ?? "idle";
  const base = `/api/v2/sessions/${sessionId}/voice-capture`;

  async function start(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    try {
      await api(base, {
        method: "POST",
        body: JSON.stringify({
          speaker_name: speakerName,
          recorded_by: recordedBy,
          consent_text: DEFAULT_CONSENT,
          consent_accepted: accepted,
          intended_use: DEFAULT_USE,
        }),
      });
      setOpen(false);
      setAccepted(false);
    } catch (caught) {
      onError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    try {
      await api(base, { method: "DELETE" });
    } catch (caught) {
      onError(caught instanceof Error ? caught.message : String(caught));
    }
  }

  if (state === "collecting" || state === "saving") {
    return (
      <div className="speech-card__row live-voice-capture" role="status">
        <span>
          {state === "saving"
            ? t("Saving the speaker's voice…")
            : t("Learning the speaker's voice: {{seconds}} of {{target}} s of clear speech", {
                seconds: Math.floor(status?.collected_seconds ?? 0),
                target: Math.round(status?.target_seconds ?? 25),
              })}
        </span>
        <button className="button button--quiet" onClick={() => void cancel()} type="button">
          {t("Cancel")}
        </button>
      </div>
    );
  }

  return (
    <div className="live-voice-capture">
      {state === "ready" && (
        <p role="status">{t("Now speaking in {{name}}'s voice.", { name: status?.speaker_name ?? "" })}</p>
      )}
      {(state === "failed" || state === "cancelled") && status?.message && (
        <p role="alert">{status.message}</p>
      )}
      {!open ? (
        <button
          className="button button--quiet"
          disabled={disabled}
          onClick={() => setOpen(true)}
          type="button"
        >
          {state === "ready" ? t("Learn the voice again") : t("Use the speaker's voice")}
        </button>
      ) : (
        <form className="live-voice-capture__form" onSubmit={(event) => void start(event)}>
          <label>
            <span>{t("Speaker")}</span>
            <input
              dir="auto"
              required
              minLength={2}
              value={speakerName}
              onChange={(event) => setSpeakerName(event.target.value)}
            />
          </label>
          <label>
            <span>{t("Consent confirmed by")}</span>
            <input
              required
              minLength={2}
              value={recordedBy}
              onChange={(event) => setRecordedBy(event.target.value)}
            />
          </label>
          <p className="live-voice-capture__consent" lang="en">{DEFAULT_CONSENT}</p>
          <label className="checkbox">
            <input
              type="checkbox"
              checked={accepted}
              onChange={(event) => setAccepted(event.target.checked)}
            />
            <span>{t("The speaker has agreed to this.")}</span>
          </label>
          <small>
            {t("About 25 seconds of his speech from this session are kept as his voice sample; nothing is kept before you confirm.")}
          </small>
          <div className="live-voice-capture__actions">
            <button className="button" disabled={busy || !accepted} type="submit">
              {t("Learn his voice now")}
            </button>
            <button className="button button--quiet" onClick={() => setOpen(false)} type="button">
              {t("Cancel")}
            </button>
          </div>
        </form>
      )}
    </div>
  );
}
