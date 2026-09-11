import { useEffect, useRef, type ReactNode } from "react";
import { useI18n } from "./i18n";
import type {
  CaptionTextRun,
  LiveReference,
  TargetLocale,
} from "./types";

interface TypedCaptionProps {
  runs?: CaptionTextRun[];
  fallback: string;
  references: LiveReference[];
  className?: string;
  dir: "ltr" | "rtl";
  lang: string;
  renderSpeech?: (text: string, offset: number) => ReactNode;
  renderSacred?: (text: string, offset: number) => ReactNode;
}

function referenceForRun(
  run: CaptionTextRun,
  references: LiveReference[],
): LiveReference | undefined {
  return references.find((reference) => reference.id === run.reference_id);
}

export function TypedCaption({
  runs,
  fallback,
  references,
  className,
  dir,
  lang,
  renderSacred,
  renderSpeech,
}: TypedCaptionProps) {
  const usableRuns = runs?.length
    ? runs
    : [{ kind: "speech" as const, text: fallback }];
  let offset = 0;
  return (
    <p className={className} dir={dir} lang={lang}>
      {usableRuns.map((run, index) => {
        const start = offset;
        offset += run.text.length;
        if (run.kind === "speech") {
          return (
            <span key={`speech:${start}:${index}`}>
              {renderSpeech ? renderSpeech(run.text, start) : run.text}
            </span>
          );
        }
        const reference = referenceForRun(run, references);
        if (!reference) return run.text;
        return (
          <span
            className={`sacred-run sacred-run--${run.kind}`}
            data-reference={reference.reference}
            key={`${reference.id}:${start}:${index}`}
          >
            {renderSacred ? renderSacred(run.text, start) : run.text}
          </span>
        );
      })}
    </p>
  );
}

interface ReferenceSourceDrawerProps {
  reference: LiveReference | null;
  targetLocales: TargetLocale[];
  advanced?: boolean;
  busy?: boolean;
  canApply?: boolean;
  onApply?: (reference: LiveReference) => void;
  onClose: () => void;
}

const localeLabels: Record<TargetLocale, string> = {
  en: "English",
  de: "German",
};

export function ReferenceSourceDrawer({
  reference,
  targetLocales,
  advanced = false,
  busy = false,
  canApply = false,
  onApply,
  onClose,
}: ReferenceSourceDrawerProps) {
  const { t } = useI18n();
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || !reference) return;
    if (!dialog.open) dialog.showModal();
    return () => {
      if (dialog.open) dialog.close();
    };
  }, [reference]);

  if (!reference) return null;
  const kindLabel = reference.kind === "quran" ? t("Quran") : t("Hadith");
  return (
    <dialog
      aria-labelledby="sacred-source-title"
      className="sacred-source-dialog"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClick={(event) => {
        if (event.target === dialogRef.current) onClose();
      }}
      ref={dialogRef}
    >
      <div className={`sacred-source-sheet sacred-source-sheet--${reference.kind}`}>
        <header>
          <div>
            <span>{kindLabel}</span>
            <h2 id="sacred-source-title"><bdi>{reference.reference}</bdi></h2>
            {reference.alternate_references.length > 0 && (
              <small><bdi>{reference.alternate_references.join(" · ")}</bdi></small>
            )}
          </div>
          <button
            aria-label={t("Close source")}
            className="source-dialog-close"
            onClick={onClose}
            type="button"
          >
            ×
          </button>
        </header>

        {reference.detected_text && (
          <section>
            <span>{t("Spoken portion")}</span>
            <p dir="rtl" lang="ar">{reference.detected_text}</p>
          </section>
        )}
        {reference.canonical_arabic_text && (
          <section>
            <span>{t("Complete reviewed source text")}</span>
            <p dir="rtl" lang="ar">{reference.canonical_arabic_text}</p>
          </section>
        )}
        {reference.display_verified && !reference.accepted && (
          <p className="source-translation-note" role="note">
            {t("The caption translation was generated locally. The reviewed translations below describe the complete source.")}
          </p>
        )}
        <div className="sacred-source-translations">
          {targetLocales.map((locale) => {
            const full = reference.canonical_translations[locale];
            const excerpt = reference.canonical_translation_replacements[locale];
            return (
              <section key={locale}>
                <span>{t(localeLabels[locale])}</span>
                {excerpt && excerpt !== full && (
                  <p lang={locale} dir="ltr">
                    <strong>{t("Matched reviewed excerpt")}: </strong>{excerpt}
                  </p>
                )}
                <p lang={locale} dir="ltr">
                  {full || t("No reviewed translation is available for this source.")}
                </p>
                {reference.canonical_translation_sources[locale] && (
                  <small>{reference.canonical_translation_sources[locale]}</small>
                )}
              </section>
            );
          })}
        </div>

        <footer>
          <div>
            <strong>{reference.source_attribution || reference.source_name}</strong>
            {reference.corpus_version && <small>{reference.corpus_version}</small>}
          </div>
          {reference.source_url && (
            <a href={reference.source_url} rel="noreferrer" target="_blank">
              {t("Open source")}
            </a>
          )}
          {reference.verification_url && (
            <a
              href={reference.verification_url}
              rel="noreferrer"
              target="_blank"
            >
              {t("Verify collection reference")}
            </a>
          )}
          {canApply && onApply && (
            <button
              className="button button--primary"
              disabled={busy}
              onClick={() => onApply(reference)}
              type="button"
            >
              {t("Apply reviewed source")}
            </button>
          )}
        </footer>
        {advanced && (
          <details className="source-diagnostics">
            <summary>{t("Match diagnostics")}</summary>
            <code dir="ltr">
              {Math.round(reference.confidence * 100)}% · {reference.decision} · {reference.source_name}
            </code>
          </details>
        )}
      </div>
    </dialog>
  );
}
