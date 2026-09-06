import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { connectEvents } from "./api";
import { upsertOutput } from "./captionOutputState";
import { TypedCaption } from "./SacredText";
import type { CaptionOutput, TargetLocale } from "./types";

export function OverlayApp() {
  const query = useMemo(() => new URLSearchParams(window.location.search), []);
  const [outputs, setOutputs] = useState<CaptionOutput[]>([]);
  const displayed = useRef<CaptionOutput[]>([]);
  const language = query.get("language") ?? "en";
  const locales: TargetLocale[] = language === "both" ? ["en", "de"] : [language === "de" ? "de" : "en"];
  const sessionId = query.get("session");
  const token = query.get("token");
  useEffect(() => {
    document.documentElement.classList.add("overlay-page");
    if (!sessionId || !token) return () => document.documentElement.classList.remove("overlay-page");
    const connection = connectEvents(sessionId, "output", token, (event) => {
      if (event.type === "stream.snapshot") setOutputs(event.payload.outputs ?? []);
      else if (event.payload.output) {
        const incoming = event.payload.output;
        setOutputs((current) => upsertOutput(current, incoming));
      } else if (event.type === "segments.discarded") {
        const ids = (event.payload.segment_ids as string[]) ?? [];
        setOutputs((current) => current.filter((output) => !ids.includes(output.segment_id)));
      }
    }, () => {});
    return () => {
      connection.close();
      document.documentElement.classList.remove("overlay-page");
    };
  }, [sessionId, token]);

  // A correction updates history; it cannot pull the overlay back to an old ID.
  const ordered = outputs.filter((output) => output.locale === locales[0])
    .sort((a, b) => b.semantic_sequence - a.semantic_sequence || b.start_seconds - a.start_seconds);
  const ready = ordered.find((output) => locales.every((locale) => outputs.some((candidate) =>
    candidate.segment_id === output.segment_id && candidate.locale === locale &&
    (locales.length === 1 || candidate.source_version === output.source_version))));
  if (ready && (!displayed.current[0] || ready.semantic_sequence >= displayed.current[0].semantic_sequence)) {
    displayed.current = locales.map((locale) => outputs.find((output) => output.segment_id === ready.segment_id && output.locale === locale)!);
  }
  if (displayed.current[0] && !outputs.some((output) => output.segment_id === displayed.current[0].segment_id)) displayed.current = [];
  const captions = displayed.current;
  const latest = captions[0];
  const size = Math.max(20, Math.min(100, Number(query.get("size")) || 46));
  const requestedMargin = Number(query.get("margin") ?? 4);
  const margin = Math.max(0, Math.min(15, Number.isFinite(requestedMargin) ? requestedMargin : 4));
  return <main className={`obs-overlay ${query.get("background") === "dark" ? "has-background" : ""}`}
    style={{ "--overlay-size": `${size}px`, "--overlay-margin": `${margin}%` } as CSSProperties}>
    {latest && <section className="obs-caption" key={latest.segment_id} aria-live="polite" aria-atomic="true">
      {captions.map((caption) => <TypedCaption key={caption.locale} className="obs-translation" dir="ltr" lang={caption.locale}
        fallback={caption.text} runs={caption.translation_runs} references={caption.references} />)}
      {query.get("arabic") === "1" && <TypedCaption className="obs-arabic" dir="rtl" lang="ar" fallback={latest.arabic_text}
        runs={latest.text_runs} references={latest.references} />}
      {query.get("citation") === "1" && latest.references.length > 0 && <small className="obs-citation" dir="auto">
        {latest.references.map((reference) => reference.reference).join(" · ")}
      </small>}
    </section>}
  </main>;
}
