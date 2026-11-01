import { useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "./api";
import { recordVoiceSample, type VoiceSampleRecorder } from "./audio";
import { useI18n } from "./i18n";
import { StudioDrawer } from "./StudioShell";
import type { VoiceProfile } from "./types";

export const DEFAULT_CONSENT =
  "I agree that a recording of my voice is used to create an AI voice that speaks the English and German translation of my khutbahs to listeners at this venue. I can withdraw this consent at any time and the recording will be deleted.";
export const DEFAULT_USE = "Spoken English and German translation of this speaker's khutbahs at this venue";

function today(): string {
  return new Date().toISOString().slice(0, 10);
}

export function VoiceProfilesDrawer({
  deviceId,
  onClose,
  onChanged,
}: {
  deviceId: string;
  onClose: () => void;
  onChanged: (profiles: VoiceProfile[]) => void;
}) {
  const { t } = useI18n();
  const [profiles, setProfiles] = useState<VoiceProfile[]>([]);
  const [sample, setSample] = useState<Blob | null>(null);
  const [sampleName, setSampleName] = useState("");
  const [recording, setRecording] = useState(false);
  const [recordedSeconds, setRecordedSeconds] = useState(0);
  const [peak, setPeak] = useState(0);
  const [speakerName, setSpeakerName] = useState("");
  const [recordedBy, setRecordedBy] = useState("");
  const [recordedOn, setRecordedOn] = useState(today);
  const [consentText, setConsentText] = useState(DEFAULT_CONSENT);
  const [intendedUse, setIntendedUse] = useState(DEFAULT_USE);
  const [accepted, setAccepted] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const recorder = useRef<VoiceSampleRecorder | null>(null);
  const timer = useRef<number | null>(null);

  async function refresh() {
    const loaded = await api<VoiceProfile[]>("/api/v2/voices");
    setProfiles(loaded);
    onChanged(loaded);
  }

  useEffect(() => {
    void refresh().catch((caught: Error) => setMessage(caught.message));
    return () => {
      if (timer.current !== null) window.clearInterval(timer.current);
      void recorder.current?.cancel();
    };
  }, []);

  async function toggleRecording() {
    setMessage("");
    if (recorder.current) {
      if (timer.current !== null) window.clearInterval(timer.current);
      const active = recorder.current;
      recorder.current = null;
      setRecording(false);
      setSample(await active.stop());
      setSampleName(t("Recording · {{seconds}} s", { seconds: Math.round(active.seconds()) }));
      return;
    }
    try {
      recorder.current = await recordVoiceSample(deviceId, setPeak);
      setRecording(true);
      setRecordedSeconds(0);
      timer.current = window.setInterval(() => {
        setRecordedSeconds(Math.round(recorder.current?.seconds() ?? 0));
      }, 250);
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : String(caught));
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!sample) return;
    const form = new FormData();
    form.set("file", sample, "reference.wav");
    form.set("speaker_name", speakerName);
    form.set("recorded_by", recordedBy);
    form.set("recorded_on", recordedOn);
    form.set("consent_text", consentText);
    form.set("consent_accepted", String(accepted));
    form.set("intended_use", intendedUse);
    setBusy(true);
    setMessage("");
    try {
      await api<VoiceProfile>("/api/v2/voices", { method: "POST", body: form });
      setSample(null);
      setSampleName("");
      setSpeakerName("");
      setAccepted(false);
      setMessage(t("Voice profile saved"));
      await refresh();
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  async function remove(profile: VoiceProfile) {
    if (!window.confirm(t("Delete the voice of {{name}}? The recording is erased.", { name: profile.consent.speaker_name }))) {
      return;
    }
    setMessage("");
    try {
      await api(`/api/v2/voices/${profile.id}`, { method: "DELETE" });
      await refresh();
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : String(caught));
    }
  }

  return (
    <StudioDrawer
      description={t("Only a speaker who agreed to it can be spoken in their own voice. Otherwise a neutral AI voice is used.")}
      onClose={onClose}
      title={t("Voice profiles")}
    >
      <section className="voice-profiles">
        {profiles.length ? (
          <ul className="voice-profile-list">
            {profiles.map((profile) => (
              <li key={profile.id}>
                <div>
                  <strong dir="auto">{profile.consent.speaker_name}</strong>
                  <small>
                    {t("Consent recorded by {{name}} on {{date}} · {{seconds}} s sample", {
                      name: profile.consent.recorded_by,
                      date: profile.consent.recorded_on,
                      seconds: Math.round(profile.duration_seconds),
                    })}
                  </small>
                </div>
                <button className="text-button" onClick={() => void remove(profile)} type="button">
                  {t("Delete")}
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className="empty-copy">{t("No consented voices yet.")}</p>
        )}

        <form className="voice-profile-form" onSubmit={submit}>
          <strong>{t("Add a consented voice")}</strong>
          <p>{t("Record 20–30 seconds of the speaker talking naturally, close to the microphone, in a quiet room.")}</p>
          <div className="voice-sample-actions">
            <button className="button button--quiet" onClick={() => void toggleRecording()} type="button">
              {recording ? t("Stop recording · {{seconds}} s", { seconds: recordedSeconds }) : t("Record sample")}
            </button>
            <label className="button button--quiet voice-sample-upload">
              {t("Upload WAV")}
              <input
                accept="audio/wav,.wav"
                onChange={(event) => {
                  const file = event.currentTarget.files?.[0];
                  if (file) {
                    setSample(file);
                    setSampleName(file.name);
                  }
                }}
                type="file"
              />
            </label>
            {recording && <meter aria-label={t("Audio peak")} max={1} min={0} value={peak} />}
            {sampleName && !recording && <small>{sampleName}</small>}
          </div>
          <label>
            {t("Speaker name")}
            <input dir="auto" onChange={(event) => setSpeakerName(event.target.value)} required value={speakerName} />
          </label>
          <label>
            {t("Recorded by")}
            <input dir="auto" onChange={(event) => setRecordedBy(event.target.value)} required value={recordedBy} />
          </label>
          <label>
            {t("Date of consent")}
            <input onChange={(event) => setRecordedOn(event.target.value)} required type="date" value={recordedOn} />
          </label>
          <label>
            {t("Consent statement read to the speaker")}
            <textarea onChange={(event) => setConsentText(event.target.value)} required value={consentText} />
          </label>
          <label>
            {t("Intended use")}
            <input onChange={(event) => setIntendedUse(event.target.value)} required value={intendedUse} />
          </label>
          <label className="voice-consent-check">
            <input checked={accepted} onChange={(event) => setAccepted(event.target.checked)} type="checkbox" />
            <span>{t("The speaker heard this statement and agreed to it")}</span>
          </label>
          <button
            className="button button--primary"
            disabled={busy || recording || !sample || !accepted || !speakerName.trim() || !recordedBy.trim()}
            type="submit"
          >
            {t("Save voice profile")}
          </button>
          {message && <p role="status">{message}</p>}
        </form>
      </section>
    </StudioDrawer>
  );
}
