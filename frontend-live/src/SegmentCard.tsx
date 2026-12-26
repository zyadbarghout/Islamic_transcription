import {
  memo,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { api } from "./api";
import { translateRuntimeText, useI18n } from "./i18n";
import { ReferenceSourceDrawer, TypedCaption } from "./SacredText";
import type {
  CaptionTextRun,
  CaptionOutput,
  LiveReference,
  LiveSegment,
  ReferenceSearchResponse,
  SegmentRevision,
  SegmentSuggestionResponse,
  SuggestionField,
  TargetLocale,
  TextSuggestion,
} from "./types";

interface SegmentCardProps {
  segment: LiveSegment;
  targetLocales?: TargetLocale[];
  earlyOutput?: boolean;
  outputs?: CaptionOutput[];
  canPublish?: boolean;
  queuePosition?: number;
  advanced?: boolean;
  latestModeratorRevision?: number;
  onChange: (segment: LiveSegment) => void;
  onDiscard: (segmentId: string) => void;
}

interface TokenSpan {
  text: string;
  start: number;
  end: number;
}

interface ActiveSelection extends TokenSpan {
  field: SuggestionField;
}

interface UndoState {
  field: SuggestionField;
  value: string;
  label: string;
}

interface WordDiffPart {
  kind: "same" | "removed" | "added";
  words: string[];
}

interface AsrAlternativeChoice {
  provider: string;
  replacement: string;
}

export interface AsrWordAlternative {
  start: number;
  end: number;
  current: string;
  choices: AsrAlternativeChoice[];
}

const reasonLabels: Record<string, string> = {
  review_all: "Manual review policy",
  moderator_hold: "Held by reviewer",
  moderator_editing: "Editing in progress",
  low_asr_confidence: "Low speech confidence",
  hadith_requires_review: "Hadith requires verification",
  sacred_text_candidate: "Possible Quran quotation",
  embedded_quran_requires_review: "Quran quotation inside commentary",
  translation_unavailable: "Translation unavailable",
  translation_en_unavailable: "English translation unavailable",
  translation_de_unavailable: "German translation unavailable",
  translation_en_review_required: "English translation needs review",
  translation_de_review_required: "German translation needs review",
  asr_engine_disagreement: "Speech engines disagree",
  asr_possible_omission: "One speech engine may have omitted words",
  asr_critical_term_disagreement: "Important terminology differs between engines",
  asr_number_disagreement: "A spoken number differs between engines",
};

const sourceLabels: Record<TextSuggestion["source"], string> = {
  venue_hint: "Venue hint",
  terminology: "Terminology",
  reference_candidate: "Reference candidate",
  asr_candidate: "Alternative transcription",
  quran_vocabulary: "Quran vocabulary",
  local_context: "Local context",
};

const localeLabels: Record<TargetLocale, string> = {
  en: "English",
  de: "German",
};

function fieldLocale(field: SuggestionField): TargetLocale | null {
  if (field === "arabic") return null;
  return field === "translation_de" ? "de" : "en";
}

function translationText(
  segment: LiveSegment,
  locale: TargetLocale,
): string {
  return segment.translations?.[locale] ??
    (locale === "en" ? segment.translation ?? "" : "");
}

function translationDisplayText(
  segment: LiveSegment,
  locale: TargetLocale,
): string {
  return translationText(segment, locale) || segment.translation_drafts?.[locale] || "";
}

function segmentFieldText(
  segment: LiveSegment,
  field: SuggestionField,
): string {
  const locale = fieldLocale(field);
  return locale
    ? translationDisplayText(segment, locale)
    : segment.arabic_text;
}

function mergeIncomingCompletion(
  previousSource: string,
  incomingSource: string,
  reviewerDraft: string,
): string {
  if (incomingSource === previousSource) return reviewerDraft;
  if (incomingSource.startsWith(previousSource)) {
    return reviewerDraft + incomingSource.slice(previousSource.length);
  }
  return reviewerDraft === previousSource
    ? incomingSource
    : reviewerDraft;
}

interface ReferenceReviewPanelProps {
  references: LiveReference[];
  advanced: boolean;
  onOpen: (reference: LiveReference) => void;
}

function ReferenceReviewPanel({
  references,
  advanced,
  onOpen,
}: ReferenceReviewPanelProps) {
  const { t } = useI18n();
  const [showOtherMatches, setShowOtherMatches] = useState(false);
  const otherMatchesId = useId();
  const acceptedCount = references.filter(
    (reference) => reference.accepted || reference.display_verified,
  ).length;
  const orderedReferences = [...references].sort((left, right) => {
    const leftPriority = [
      Number(left.accepted),
      Number(left.display_verified),
      Number(left.decision === "auto_verified"),
      left.confidence,
      Number(left.source_name.startsWith("HadeethEnc reviewed")),
    ];
    const rightPriority = [
      Number(right.accepted),
      Number(right.display_verified),
      Number(right.decision === "auto_verified"),
      right.confidence,
      Number(right.source_name.startsWith("HadeethEnc reviewed")),
    ];
    for (let index = 0; index < leftPriority.length; index += 1) {
      if (leftPriority[index] !== rightPriority[index]) {
        return rightPriority[index] - leftPriority[index];
      }
    }
    return 0;
  });
  const primaryReference = orderedReferences[0];
  // Alternate collection citations belong to the same narration cluster and
  // are already listed in its source drawer. Only genuinely competing match
  // records belong behind the "other matches" disclosure.
  const otherReferences = orderedReferences.slice(1);

  const referenceButton = (
    reference: LiveReference,
    primary = false,
  ) => (
    <button
      className={`reference-chip reference-chip--${reference.kind} ${
        reference.accepted || reference.display_verified ? "is-accepted" : ""
      } ${primary ? "is-primary-match" : ""}`}
      key={reference.id || `${reference.kind}:${reference.reference}`}
      onClick={() => onOpen(reference)}
      type="button"
    >
      <span aria-hidden="true">{reference.kind === "quran" ? "۞" : "◆"}</span>
      <bdi>{reference.reference}</bdi>
      {advanced && <small>{Math.round(reference.confidence * 100)}%</small>}
    </button>
  );

  return (
    <section
      aria-label={t("Reference check")}
      className={`reference-strip ${
        acceptedCount > 0 ? "has-accepted-reference" : ""
      }`}
    >
      <strong>
        {acceptedCount > 0 ? t("Verified source") : t("Possible source")}
      </strong>
      <div className="reference-strip__matches">
        {referenceButton(primaryReference, true)}
        {otherReferences.length > 0 && (
          <button
            aria-controls={otherMatchesId}
            aria-expanded={showOtherMatches}
            className="reference-more-toggle"
            onClick={() => setShowOtherMatches((current) => !current)}
            type="button"
          >
            <span aria-hidden="true">{showOtherMatches ? "−" : "+"}</span>
            {showOtherMatches
              ? t("Hide other matches")
              : otherReferences.length === 1
                ? t("One other match")
                : t("{{count}} other matches", {
                    count: otherReferences.length,
                  })}
          </button>
        )}
        {showOtherMatches && otherReferences.length > 0 && (
          <div
            aria-label={t("Other reference matches")}
            className="reference-strip__secondary"
            id={otherMatchesId}
            role="group"
          >
            {otherReferences.map((reference) =>
              referenceButton(reference),
            )}
          </div>
        )}
      </div>
    </section>
  );
}

function translationFailed(
  segment: LiveSegment,
  locale: TargetLocale,
): boolean {
  return (
    Boolean(segment.translation_errors?.[locale]) ||
    segment.review_reasons.includes("translation_unavailable") ||
    segment.review_reasons.includes(`translation_${locale}_unavailable`)
  );
}

function missingTranslationLabel(
  segment: LiveSegment,
  locale: TargetLocale,
  languageLabel: string,
  t: (source: string, parameters?: Record<string, string | number>) => string,
): string {
  if (translationFailed(segment, locale)) {
    return t("{{language}} failed", { language: languageLabel });
  }
  if (
    segment.stage === "assembling" ||
    segment.stage === "final" ||
    segment.stage === "translating"
  ) {
    return t("{{language}} translating…", { language: languageLabel });
  }
  return t("{{language}} unavailable", { language: languageLabel });
}

function translationErrorLabel(
  error: string,
  t: (source: string) => string,
): string {
  const detail = error.replace(/^(?:local|pipeline):\s*/i, "");
  if (/timed out/i.test(detail)) return t("The local model timed out.");
  if (/truncated/i.test(detail)) return t("The local model stopped before finishing.");
  if (/empty/i.test(detail)) return t("The local model returned no translation.");
  if (/Arabic source|prompt text/i.test(detail)) {
    return t("The local model returned invalid text instead of a translation.");
  }
  if (/No reviewed reference translation/i.test(detail)) {
    return t("This corpus has no reviewed translation for the selected language.");
  }
  return detail || t("The translation engine did not return usable text.");
}

function tokenSpans(text: string, field: SuggestionField): TokenSpan[] {
  const pattern =
    field === "arabic"
      ? /[\p{Script=Arabic}\p{L}\p{M}\p{N}]+/gu
      : /[\p{L}\p{M}\p{N}]+(?:[’'\-][\p{L}\p{M}\p{N}]+)*/gu;
  return Array.from(text.matchAll(pattern)).map((match) => ({
    text: match[0],
    start: match.index,
    end: match.index + match[0].length,
  }));
}

function normalizedArabicWords(text: string): string[] {
  return text
    .normalize("NFKD")
    .replace(/[\u064b-\u065f\u0670\u06d6-\u06ed]/g, "")
    .replace(/[إأآٱ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/ة/g, "ه")
    .replace(/[^\p{Script=Arabic}\p{L}\p{N}]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

export function materiallyDifferentTranscriptions(
  left: string,
  right: string,
): boolean {
  return normalizedArabicWords(left).join(" ") !==
    normalizedArabicWords(right).join(" ");
}

export function wordDiff(left: string, right: string): WordDiffPart[] {
  const before = left.trim().split(/\s+/).filter(Boolean);
  const after = right.trim().split(/\s+/).filter(Boolean);
  const rows = before.length + 1;
  const columns = after.length + 1;
  const lcs = Array.from({ length: rows }, () =>
    Array<number>(columns).fill(0),
  );
  for (let leftIndex = before.length - 1; leftIndex >= 0; leftIndex -= 1) {
    for (let rightIndex = after.length - 1; rightIndex >= 0; rightIndex -= 1) {
      lcs[leftIndex][rightIndex] =
        normalizedArabicWords(before[leftIndex]).join(" ") ===
        normalizedArabicWords(after[rightIndex]).join(" ")
          ? 1 + lcs[leftIndex + 1][rightIndex + 1]
          : Math.max(
              lcs[leftIndex + 1][rightIndex],
              lcs[leftIndex][rightIndex + 1],
            );
    }
  }
  const atomic: WordDiffPart[] = [];
  let leftIndex = 0;
  let rightIndex = 0;
  while (leftIndex < before.length || rightIndex < after.length) {
    if (
      leftIndex < before.length &&
      rightIndex < after.length &&
      normalizedArabicWords(before[leftIndex]).join(" ") ===
        normalizedArabicWords(after[rightIndex]).join(" ")
    ) {
      atomic.push({ kind: "same", words: [before[leftIndex]] });
      leftIndex += 1;
      rightIndex += 1;
    } else if (
      rightIndex < after.length &&
      (leftIndex >= before.length ||
        lcs[leftIndex][rightIndex + 1] > lcs[leftIndex + 1][rightIndex])
    ) {
      atomic.push({ kind: "added", words: [after[rightIndex]] });
      rightIndex += 1;
    } else {
      atomic.push({ kind: "removed", words: [before[leftIndex]] });
      leftIndex += 1;
    }
  }
  return atomic.reduce<WordDiffPart[]>((parts, part) => {
    const previous = parts.at(-1);
    if (previous?.kind === part.kind) previous.words.push(...part.words);
    else parts.push({ kind: part.kind, words: [...part.words] });
    return parts;
  }, []);
}

function normalizedArabicToken(token: TokenSpan): string {
  return normalizedArabicWords(token.text).join(" ");
}

export function asrWordAlternatives(
  currentText: string,
  candidates: LiveSegment["asr_candidates"],
  exposeReviewCandidates = false,
): AsrWordAlternative[] {
  // Once verification has selected an authoritative transcript, the rejected
  // engine output is diagnostic evidence—not an editing recommendation. The
  // old UI presented that rejected wording as "Possible wording" and a single
  // click could replace Cohere/Quran-supported text with the known-worse live
  // hypothesis. Contextual reviewer suggestions remain available separately.
  if (
    candidates.some((candidate) => candidate.selected) &&
    !exposeReviewCandidates
  ) return [];

  const currentTokens = tokenSpans(currentText, "arabic");
  const alternatives = new Map<string, AsrWordAlternative>();
  const seenCandidates = new Set<string>();

  for (const candidate of candidates) {
    const candidateKey = normalizedArabicWords(candidate.text).join(" ");
    if (
      seenCandidates.has(candidateKey) ||
      !materiallyDifferentTranscriptions(currentText, candidate.text)
    ) {
      continue;
    }
    seenCandidates.add(candidateKey);
    const candidateTokens = tokenSpans(candidate.text, "arabic");
    const lcs = Array.from({ length: currentTokens.length + 1 }, () =>
      Array<number>(candidateTokens.length + 1).fill(0),
    );
    for (let left = currentTokens.length - 1; left >= 0; left -= 1) {
      for (let right = candidateTokens.length - 1; right >= 0; right -= 1) {
        lcs[left][right] =
          normalizedArabicToken(currentTokens[left]) ===
          normalizedArabicToken(candidateTokens[right])
            ? 1 + lcs[left + 1][right + 1]
            : Math.max(lcs[left + 1][right], lcs[left][right + 1]);
      }
    }

    type DiffRange = {
      leftStart: number;
      leftEnd: number;
      rightStart: number;
      rightEnd: number;
    };
    const ranges: DiffRange[] = [];
    let left = 0;
    let right = 0;
    while (left < currentTokens.length || right < candidateTokens.length) {
      if (
        left < currentTokens.length &&
        right < candidateTokens.length &&
        normalizedArabicToken(currentTokens[left]) ===
          normalizedArabicToken(candidateTokens[right])
      ) {
        left += 1;
        right += 1;
        continue;
      }
      const range: DiffRange = {
        leftStart: left,
        leftEnd: left,
        rightStart: right,
        rightEnd: right,
      };
      while (left < currentTokens.length || right < candidateTokens.length) {
        if (
          left < currentTokens.length &&
          right < candidateTokens.length &&
          normalizedArabicToken(currentTokens[left]) ===
            normalizedArabicToken(candidateTokens[right])
        ) break;
        if (
          right < candidateTokens.length &&
          (left >= currentTokens.length ||
            lcs[left][right + 1] > lcs[left + 1][right])
        ) {
          right += 1;
          range.rightEnd = right;
        } else if (left < currentTokens.length) {
          left += 1;
          range.leftEnd = left;
        }
      }
      ranges.push(range);
    }

    // Cohere often changes a short phrase around one shared function word.
    // Showing separate delete/insert chips is confusing (for example
    // ``موسيقى إنه هو`` -> ``إنه هو الغفور الرحيم``). Merge corrections
    // separated by at most one unchanged token into one contextual action.
    const merged = ranges.reduce<DiffRange[]>((items, range) => {
      const previous = items.at(-1);
      if (
        previous &&
        range.leftStart - previous.leftEnd <= 1 &&
        range.rightStart - previous.rightEnd <= 1
      ) {
        previous.leftEnd = range.leftEnd;
        previous.rightEnd = range.rightEnd;
      } else {
        items.push({ ...range });
      }
      return items;
    }, []);

    for (const rawRange of merged) {
      const range = { ...rawRange };
      if (range.leftStart === range.leftEnd) {
        if (range.leftStart > 0) {
          range.leftStart -= 1;
          range.rightStart = Math.max(0, range.rightStart - 1);
        } else if (currentTokens.length) {
          range.leftEnd = 1;
          range.rightEnd = Math.min(candidateTokens.length, range.rightEnd + 1);
        }
      }
      const affected = currentTokens.slice(range.leftStart, range.leftEnd);
      const replacementTokens = candidateTokens.slice(
        range.rightStart,
        range.rightEnd,
      );
      // A verifier whose retained audio began late can disagree with an
      // entire paragraph prefix. That is useful diagnostic evidence, but not
      // a safe one-click replacement. Keep only localized corrections.
      if (
        !affected.length ||
        affected.length > 12 ||
        replacementTokens.length > 12
      ) continue;
      const start = affected[0].start;
      const end = affected.at(-1)!.end;
      const current = currentText.slice(start, end);
      const replacement = replacementTokens.map((token) => token.text).join(" ");
      const key = `${start}:${end}:${current}`;
      const entry = alternatives.get(key) ?? {
        start,
        end,
        current,
        choices: [],
      };
      if (!entry.choices.some((choice) => choice.replacement === replacement)) {
        entry.choices.push({ provider: candidate.provider, replacement });
      }
      alternatives.set(key, entry);
    }
  }

  return [...alternatives.values()].sort((left, right) => left.start - right.start);
}

function escapeMarkup(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function editableCaptionMarkup(
  runs: CaptionTextRun[] | undefined,
  fallback: string,
  references: LiveReference[],
  asrAlternatives: AsrWordAlternative[] = [],
): string {
  const usableRuns = runs?.length
    ? runs
    : [{ kind: "speech" as const, text: fallback }];
  let runStart = 0;
  return usableRuns
    .map((run) => {
      const runEnd = runStart + run.text.length;
      const containedAlternatives = asrAlternatives
        .filter(
          (alternative) =>
            alternative.start >= runStart && alternative.end <= runEnd,
        )
        .sort(
          (left, right) =>
            left.start - right.start ||
            left.end - left.start - (right.end - right.start),
        )
        .filter((alternative, index, all) => {
          const previous = all[index - 1];
          return !previous || alternative.start >= previous.end;
        });
      let cursor = 0;
      const text = containedAlternatives
        .map((alternative) => {
          const localStart = alternative.start - runStart;
          const localEnd = alternative.end - runStart;
          const prefix = escapeMarkup(run.text.slice(cursor, localStart));
          const marked = `<span class="asr-alternative-word" data-asr-start="${alternative.start}" data-asr-end="${alternative.end}">${escapeMarkup(
            run.text.slice(localStart, localEnd),
          )}</span>`;
          cursor = localEnd;
          return prefix + marked;
        })
        .join("") + escapeMarkup(run.text.slice(cursor));
      runStart = runEnd;
      if (run.kind === "speech") return `<span>${text}</span>`;
      const reference = references.find((item) => item.id === run.reference_id);
      if (!reference) return `<span>${text}</span>`;
      return `<span class="sacred-run sacred-run--${run.kind}" data-reference="${escapeMarkup(
        reference.reference,
      )}">${text}</span>`;
    })
    .join("");
}

interface DirectCaptionEditorProps {
  ariaLabel: string;
  className: string;
  dir: "ltr" | "rtl";
  disabled: boolean;
  fallback: string;
  lang: string;
  references: LiveReference[];
  runs?: CaptionTextRun[];
  asrAlternatives?: AsrWordAlternative[];
  onActivate: () => void;
  onAlternative?: (alternative: AsrWordAlternative) => void;
  onCancel: () => void;
  onCommit: () => void;
  onDraft: (value: string) => void;
  onSelection: (start: number, end: number, text: string) => void;
}

function DirectCaptionEditor({
  ariaLabel,
  className,
  dir,
  disabled,
  fallback,
  lang,
  references,
  runs,
  asrAlternatives = [],
  onActivate,
  onAlternative,
  onCancel,
  onCommit,
  onDraft,
  onSelection,
}: DirectCaptionEditorProps) {
  const editor = useRef<HTMLDivElement>(null);
  const focused = useRef(false);
  const alternativePointerDown = useRef(false);
  const markup = editableCaptionMarkup(
    runs,
    fallback,
    references,
    asrAlternatives,
  );
  const initialMarkup = useRef(markup);
  const renderedFallback = useRef(fallback);
  const assignEditor = useCallback((node: HTMLDivElement | null) => {
    editor.current = node;
    if (node && !node.hasChildNodes()) {
      // A callback ref runs during the commit and before layout effects/paint,
      // so the first frame is seeded without making React own innerHTML. React
      // owning it would reset an active reviewer draft on every unrelated
      // status render.
      node.innerHTML = initialMarkup.current;
    }
  }, []);

  function replaceMarkupPreservingSelection(root: HTMLDivElement, html: string) {
    const selected = window.getSelection();
    let offsets: { start: number; end: number } | null = null;
    if (selected && selected.rangeCount > 0) {
      const range = selected.getRangeAt(0);
      if (root.contains(range.commonAncestorContainer)) {
        const beforeStart = range.cloneRange();
        beforeStart.selectNodeContents(root);
        beforeStart.setEnd(range.startContainer, range.startOffset);
        const beforeEnd = range.cloneRange();
        beforeEnd.selectNodeContents(root);
        beforeEnd.setEnd(range.endContainer, range.endOffset);
        offsets = {
          start: beforeStart.toString().length,
          end: beforeEnd.toString().length,
        };
      }
    }

    root.innerHTML = html;
    if (!offsets || !selected) return;

    const pointAt = (requested: number) => {
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let remaining = requested;
      let node = walker.nextNode();
      let last: Node = root;
      while (node) {
        last = node;
        const length = node.textContent?.length ?? 0;
        if (remaining <= length) return { node, offset: remaining };
        remaining -= length;
        node = walker.nextNode();
      }
      return { node: last, offset: last.textContent?.length ?? 0 };
    };
    const start = pointAt(offsets.start);
    const end = pointAt(offsets.end);
    const restored = document.createRange();
    restored.setStart(start.node, start.offset);
    restored.setEnd(end.node, end.offset);
    selected.removeAllRanges();
    selected.addRange(restored);
  }

  useLayoutEffect(() => {
    // Focus can move from the caption into its correction tray while the
    // caption is still considered the active editing field. In that state an
    // authoritative completion/replacement must be painted immediately so
    // the reviewer sees the new source while their pending inline edit stays
    // open. Only protect the DOM while the caret is actually inside it.
    const root = editor.current;
    if (!root) return;
    const activelyEditing = document.activeElement === root;
    const previousSource = renderedFallback.current;

    if (activelyEditing && fallback === previousSource) {
      // This is a citation/style-only update. It can safely wait for blur and
      // must not disturb a live caret or reviewer draft.
      return;
    }

    const currentDraft = root.innerText;
    const visibleText = activelyEditing
      ? mergeIncomingCompletion(previousSource, fallback, currentDraft)
      : fallback;
    const nextMarkup = visibleText === fallback
      ? markup
      : escapeMarkup(visibleText);
    if (root.innerHTML !== nextMarkup) {
      replaceMarkupPreservingSelection(root, nextMarkup);
    }
    renderedFallback.current = fallback;
  }, [fallback, markup]);

  function reportSelection() {
    const root = editor.current;
    const selected = window.getSelection();
    if (!root || !selected || selected.rangeCount === 0 || selected.isCollapsed) {
      return;
    }
    const range = selected.getRangeAt(0);
    if (!root.contains(range.commonAncestorContainer)) return;
    const prefix = range.cloneRange();
    prefix.selectNodeContents(root);
    prefix.setEnd(range.startContainer, range.startOffset);
    const start = prefix.toString().length;
    const end = start + range.toString().length;
    if (end > start) onSelection(start, end, range.toString());
  }

  return (
    <div
      aria-label={ariaLabel}
      aria-multiline="true"
      className={`direct-caption-editor ${className}`}
      contentEditable={!disabled}
      dir={dir}
      lang={lang}
      onBlur={() => {
        focused.current = false;
        onCommit();
        if (
          editor.current &&
          editor.current.innerText.trim() === fallback.trim() &&
          editor.current.innerHTML !== markup
        ) {
          // Reference-only markup that arrived during editing is safe to
          // apply now. A changed reviewer draft remains untouched until its
          // save response supplies the next authoritative markup.
          editor.current.innerHTML = markup;
          renderedFallback.current = fallback;
        }
      }}
      onFocus={() => {
        focused.current = true;
        if (!alternativePointerDown.current) onActivate();
      }}
      onInput={(event) => onDraft(event.currentTarget.innerText)}
      onClick={(event) => {
        const marked = (event.target as HTMLElement).closest<HTMLElement>(
          ".asr-alternative-word",
        );
        if (!marked || !editor.current?.contains(marked)) return;
        const start = Number(marked.dataset.asrStart);
        const end = Number(marked.dataset.asrEnd);
        const alternative = asrAlternatives.find(
          (item) => item.start === start && item.end === end,
        );
        if (alternative) onAlternative?.(alternative);
        alternativePointerDown.current = false;
      }}
      onKeyDown={(event) => {
        if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
          event.preventDefault();
          event.currentTarget.blur();
        } else if (event.key === "Escape") {
          event.preventDefault();
          event.currentTarget.innerHTML = markup;
          onCancel();
          event.currentTarget.blur();
        }
      }}
      onKeyUp={reportSelection}
      onMouseUp={reportSelection}
      onPointerDown={(event) => {
        alternativePointerDown.current = Boolean(
          (event.target as HTMLElement).closest(".asr-alternative-word"),
        );
      }}
      ref={assignEditor}
      role="textbox"
      spellCheck
      suppressContentEditableWarning
      tabIndex={disabled ? -1 : 0}
    />
  );
}

function SegmentCardView({
  segment,
  targetLocales = ["en"],
  earlyOutput = false,
  outputs = [],
  canPublish = true,
  queuePosition,
  advanced = false,
  latestModeratorRevision,
  onChange,
  onDiscard,
}: SegmentCardProps) {
  const { t } = useI18n();
  const [editing, setEditing] = useState(false);
  const [editBase, setEditBase] = useState<LiveSegment | null>(null);
  const [arabic, setArabic] = useState(segment.arabic_text);
  const [translations, setTranslations] = useState<
    Partial<Record<TargetLocale, string>>
  >(() =>
    Object.fromEntries(
      targetLocales.map((locale) => [locale, translationDisplayText(segment, locale)]),
    ),
  );
  const [busy, setBusy] = useState(false);
  const [suggestionsBusy, setSuggestionsBusy] = useState(false);
  const [moreAlternatives, setMoreAlternatives] = useState(false);
  const [error, setError] = useState("");
  const [selection, setSelection] = useState<ActiveSelection | null>(null);
  const [asrAlternative, setAsrAlternative] =
    useState<AsrWordAlternative | null>(null);
  const [suggestionResult, setSuggestionResult] =
    useState<SegmentSuggestionResponse | null>(null);
  const [inlineReplacement, setInlineReplacement] = useState("");
  const [fieldEditing, setFieldEditing] = useState<SuggestionField | null>(
    null,
  );
  const [fieldDraft, setFieldDraft] = useState("");
  const [fieldEditBase, setFieldEditBase] = useState<{
    field: SuggestionField;
    revision: number;
    sourceText: string;
  } | null>(null);
  const [undo, setUndo] = useState<UndoState | null>(null);
  const [revisions, setRevisions] = useState<SegmentRevision[] | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  // Pointer over the card pauses its countdowns on the server; leaving
  // resumes them where they stopped. No click is needed.
  const [pointerInside, setPointerInside] = useState(false);
  const pausable = !segment.published;
  useEffect(() => {
    if (!pointerInside || !pausable) return;
    const send = (active: boolean) =>
      api<LiveSegment>(`/api/v2/segments/${segment.id}/attention`, {
        method: "POST",
        body: JSON.stringify({ active }),
      }).catch(() => null);
    void send(true);
    // The server lease is 30 s; renew it while the pointer stays.
    const renew = window.setInterval(() => void send(true), 15_000);
    return () => {
      window.clearInterval(renew);
      void send(false);
    };
  }, [pointerInside, pausable, segment.id]);
  const [autoPublishSeconds, setAutoPublishSeconds] = useState<number | null>(
    null,
  );
  const [conflict, setConflict] = useState<LiveSegment | null>(null);
  const [selectedReference, setSelectedReference] =
    useState<LiveReference | null>(null);
  const [manualTranslationLocale, setManualTranslationLocale] =
    useState<TargetLocale | null>(null);
  const suggestionRequest = useRef(0);
  const preserveReviewStateRevision = useRef<number | null>(null);
  const editingPause = useRef<Promise<LiveSegment> | null>(null);
  const editingPauseField = useRef<SuggestionField | null>(null);
  const cancelledEdit = useRef(false);

  useEffect(() => {
    if (!editing && !manualTranslationLocale) {
      setArabic(segment.arabic_text);
      setTranslations(
        Object.fromEntries(
          targetLocales.map((locale) => [
            locale,
            translationDisplayText(segment, locale),
          ]),
        ),
      );
    }
  }, [
    editing,
    manualTranslationLocale,
    segment.arabic_text,
    segment.translations,
    segment.translation_drafts,
    targetLocales,
  ]);

  useEffect(() => {
    if (
      !editing ||
      !editBase ||
      segment.revision <= editBase.revision ||
      (
        latestModeratorRevision != null &&
        latestModeratorRevision > editBase.revision
      )
    ) {
      return;
    }
    setArabic((draft) =>
      mergeIncomingCompletion(
        editBase.arabic_text,
        segment.arabic_text,
        draft,
      ),
    );
    setTranslations((drafts) =>
      Object.fromEntries(
        targetLocales.map((locale) => [
          locale,
          mergeIncomingCompletion(
            translationDisplayText(editBase, locale),
            translationDisplayText(segment, locale),
            drafts[locale] ?? "",
          ),
        ]),
      ),
    );
    setEditBase(segment);
  }, [
    editBase,
    editing,
    latestModeratorRevision,
    segment,
    targetLocales,
  ]);

  useEffect(() => {
    if (
      !fieldEditing ||
      !fieldEditBase ||
      fieldEditBase.field !== fieldEditing ||
      segment.revision <= fieldEditBase.revision ||
      (
        latestModeratorRevision != null &&
        latestModeratorRevision > fieldEditBase.revision
      )
    ) {
      return;
    }
    const incomingSource = segmentFieldText(segment, fieldEditing);
    setFieldDraft((draft) =>
      mergeIncomingCompletion(
        fieldEditBase.sourceText,
        incomingSource,
        draft,
      ),
    );
    setFieldEditBase({
      field: fieldEditing,
      revision: segment.revision,
      sourceText: incomingSource,
    });
  }, [
    fieldEditBase,
    fieldEditing,
    latestModeratorRevision,
    segment,
  ]);

  useEffect(() => {
    if (preserveReviewStateRevision.current === segment.revision) {
      preserveReviewStateRevision.current = null;
      return;
    }
    if (editing || fieldEditing || selection) return;
    suggestionRequest.current += 1;
    setSelection(null);
    setSuggestionResult(null);
    setAsrAlternative(null);
  }, [editing, fieldEditing, segment.revision, selection]);

  useEffect(() => {
    if (
      segment.published ||
      !segment.auto_publish_at ||
      !["auto_pending", "queued"].includes(segment.stage)
    ) {
      setAutoPublishSeconds(null);
      return;
    }
    const update = () =>
      setAutoPublishSeconds(
        Math.max(
          0,
          Math.ceil(
            (new Date(segment.auto_publish_at!).getTime() - Date.now()) /
              1_000,
          ),
        ),
      );
    update();
    // Frozen while the reviewer points at the card (the server has paused it).
    if (pointerInside) return;
    const timer = window.setInterval(update, 250);
    return () => window.clearInterval(timer);
  }, [
    pointerInside,
    segment.auto_publish_at,
    segment.id,
    segment.published,
    segment.stage,
  ]);

  useEffect(() => {
    if (segment.stage !== "translating") {
      setElapsedSeconds(0);
      return;
    }
    const started = Date.now();
    const update = () =>
      setElapsedSeconds(Math.max(0, Math.floor((Date.now() - started) / 1000)));
    update();
    const timer = window.setInterval(update, 1_000);
    return () => window.clearInterval(timer);
  }, [segment.id, segment.stage]);

  useEffect(() => {
    if (busy || suggestionsBusy) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.tagName === "SELECT"
      ) {
        return;
      }
      if (event.key === "Escape") {
        setSelection(null);
        setSuggestionResult(null);
        setAsrAlternative(null);
        return;
      }
      if (event.altKey && event.key === "Enter") {
        if (
          canPublish &&
          segment.bundle_status === "held" &&
          ["auto_pending", "queued", "review_required"].includes(
            segment.stage,
          ) &&
          targetLocales.every((locale) => translationText(segment, locale))
        ) {
          event.preventDefault();
          void publish();
        }
        return;
      }
      if (
        (event.metaKey || event.ctrlKey) &&
        event.key.toLowerCase() === "z" &&
        undo
      ) {
        event.preventDefault();
        void undoReplacement();
        return;
      }
      if (selection && event.key === "[") {
        event.preventDefault();
        void expandSelection("previous");
        return;
      }
      if (selection && event.key === "]") {
        event.preventDefault();
        void expandSelection("next");
        return;
      }
      const index = Number(event.key) - 1;
      const suggestion = suggestionResult?.suggestions[index];
      if (Number.isInteger(index) && index >= 0 && suggestion) {
        event.preventDefault();
        void applySuggestion(suggestion);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    busy,
    canPublish,
    segment,
    selection,
    suggestionResult,
    suggestionsBusy,
    targetLocales,
    undo,
  ]);

  async function handleActionError(caught: unknown, fallback: string) {
    const message = caught instanceof Error ? caught.message : fallback;
    if (
      message.toLowerCase().includes("revision conflict") ||
      /^expected revision \d+, found \d+$/i.test(message)
    ) {
      try {
        const latest = await api<LiveSegment>(
          `/api/v2/segments/${segment.id}`,
        );
        setConflict(latest);
        setError("");
        return;
      } catch {
        // Fall through to the original conflict message.
      }
    }
    setError(message);
  }

  async function save(
    expectedRevision = editBase?.revision ?? segment.revision,
    comparison = editBase ?? segment,
  ) {
    setBusy(true);
    setError("");
    try {
      const payload: {
        expected_revision: number;
        arabic_text?: string;
        translation?: string;
        translations?: Partial<Record<TargetLocale, string>>;
      } = { expected_revision: expectedRevision };
      if (arabic.trim() !== comparison.arabic_text) payload.arabic_text = arabic;
      const changedTranslations = Object.fromEntries(
        targetLocales
          .map((locale) => [locale, (translations[locale] ?? "").trim()] as const)
          .filter(
            ([locale, text]) =>
              Boolean(text) && text !== translationText(comparison, locale),
          ),
      ) as Partial<Record<TargetLocale, string>>;
      if (Object.keys(changedTranslations).length > 0) {
        payload.translations = changedTranslations;
      }
      if (!payload.arabic_text && !payload.translations) {
        setEditing(false);
        return;
      }
      const updated = await api<LiveSegment>(`/api/v2/segments/${segment.id}`, {
        method: "PATCH",
        body: JSON.stringify(payload),
      });
      onChange(updated);
      setEditing(false);
      setEditBase(null);
      setConflict(null);
    } catch (caught) {
      await handleActionError(caught, "Could not save");
    } finally {
      setBusy(false);
    }
  }

  function sourceTextForField(field: SuggestionField): string {
    const locale = fieldLocale(field);
    return locale
      ? translationDisplayText(segment, locale)
      : segment.arabic_text;
  }

  async function holdForReview(): Promise<LiveSegment | null> {
    if (
      segment.published ||
      !(
        segment.stage === "auto_pending" ||
        (segment.stage === "queued" && segment.auto_publish_at) ||
        segment.review_reasons.includes("moderator_editing")
      )
    ) {
      return segment;
    }
    setBusy(true);
    setError("");
    try {
      const updated = await api<LiveSegment>(
        `/api/v2/segments/${segment.id}/hold`,
        {
          method: "POST",
          body: JSON.stringify({
            expected_revision: segment.revision,
          }),
        },
      );
      preserveReviewStateRevision.current = updated.revision;
      onChange(updated);
      return updated;
    } catch (caught) {
      await handleActionError(caught, "Could not hold caption");
      return null;
    } finally {
      setBusy(false);
    }
  }

  async function loadSuggestions(
    field: SuggestionField,
    start: number,
    end: number,
    selectedTextOverride?: string,
    includeModel = false,
  ) {
    const initialSource = sourceTextForField(field);
    const selectedText = selectedTextOverride ?? initialSource.slice(start, end);
    const request = suggestionRequest.current + 1;
    suggestionRequest.current = request;
    setSelection({
      field,
      start,
      end,
      text: selectedText,
    });
    setInlineReplacement(selectedText);
    setMoreAlternatives(includeModel);
    setSuggestionResult(null);
    setSuggestionsBusy(true);
    setError("");
    try {
      const requestFor = (
        working: LiveSegment,
        requestedStart: number,
        requestedEnd: number,
      ) =>
        api<SegmentSuggestionResponse>(
          `/api/v2/segments/${segment.id}/suggestions`,
          {
            method: "POST",
            body: JSON.stringify({
              expected_revision: working.revision,
              field,
              include_model: includeModel,
              start_char: requestedStart,
              end_char: requestedEnd,
            }),
          },
        );
      let result: SegmentSuggestionResponse;
      try {
        let working = segment;
        let requestedStart = start;
        let requestedEnd = end;
        const storedText = segmentFieldText(working, field);
        if (storedText.slice(start, end) !== selectedText) {
          working = await api<LiveSegment>(`/api/v2/segments/${segment.id}`);
          const refreshedText = segmentFieldText(working, field);
          requestedStart = refreshedText.indexOf(selectedText);
          requestedEnd = requestedStart + selectedText.length;
          if (requestedStart < 0) {
            throw new Error("The caption changed before alternatives were opened");
          }
          onChange(working);
        }
        result = await requestFor(working, requestedStart, requestedEnd);
      } catch (caught) {
        const message = caught instanceof Error ? caught.message : "";
        if (!/revision conflict|expected revision/i.test(message)) throw caught;
        const latest = await api<LiveSegment>(`/api/v2/segments/${segment.id}`);
        const latestText = segmentFieldText(latest, field);
        const latestStart = latestText.indexOf(selectedText);
        if (latestStart < 0) throw caught;
        const duplicate = latestText.indexOf(selectedText, latestStart + 1);
        if (duplicate >= 0) throw caught;
        const latestEnd = latestStart + selectedText.length;
        onChange(latest);
        setSelection({
          field,
          start: latestStart,
          end: latestEnd,
          text: selectedText,
        });
        result = await requestFor(latest, latestStart, latestEnd);
      }
      if (request === suggestionRequest.current) {
        setSuggestionResult(result);
      }
    } catch (caught) {
      if (request === suggestionRequest.current) {
        setError(
          caught instanceof Error ? caught.message : "Could not load alternatives",
        );
      }
    } finally {
      if (request === suggestionRequest.current) setSuggestionsBusy(false);
    }
  }

  async function expandSelection(direction: "previous" | "next") {
    if (!selection) return;
    const tokens = tokenSpans(
      sourceTextForField(selection.field),
      selection.field,
    );
    const selectedTokens = tokens.filter(
      (token) =>
        token.start >= selection.start &&
        token.end <= selection.end,
    );
    if (!selectedTokens.length || selectedTokens.length >= 8) return;
    const firstIndex = tokens.findIndex(
      (token) => token.start === selectedTokens[0].start,
    );
    const lastIndex = tokens.findIndex(
      (token) =>
        token.start === selectedTokens[selectedTokens.length - 1].start,
    );
    const adjacent =
      direction === "previous"
        ? tokens[firstIndex - 1]
        : tokens[lastIndex + 1];
    if (!adjacent) return;
    await loadSuggestions(
      selection.field,
      direction === "previous" ? adjacent.start : selection.start,
      direction === "next" ? adjacent.end : selection.end,
      undefined,
      true,
    );
  }

  function canExpand(direction: "previous" | "next"): boolean {
    if (!selection) return false;
    const tokens = tokenSpans(
      sourceTextForField(selection.field),
      selection.field,
    );
    const selectedTokens = tokens.filter(
      (token) =>
        token.start >= selection.start &&
        token.end <= selection.end,
    );
    if (!selectedTokens.length || selectedTokens.length >= 8) return false;
    const boundary =
      direction === "previous"
        ? selectedTokens[0]
        : selectedTokens[selectedTokens.length - 1];
    const boundaryIndex = tokens.findIndex(
      (token) => token.start === boundary.start,
    );
    return direction === "previous"
      ? boundaryIndex > 0
      : boundaryIndex >= 0 && boundaryIndex + 1 < tokens.length;
  }

  function suggestionPreview(suggestion: TextSuggestion): string {
    if (!suggestionResult) return suggestion.replacement;
    const sourceText = sourceTextForField(suggestionResult.field);
    return (
      sourceText.slice(0, suggestionResult.start_char) +
      suggestion.replacement +
      sourceText.slice(suggestionResult.end_char)
    )
      .replace(/\s+/g, " ")
      .trim();
  }

  async function applySuggestion(suggestion: TextSuggestion) {
    if (!suggestionResult) return;
    await applySelectionReplacement(
      suggestionResult.field,
      suggestionResult.start_char,
      suggestionResult.end_char,
      suggestionResult.selected_text,
      suggestion.replacement,
    );
  }

  async function applySelectionReplacement(
    field: SuggestionField,
    start: number,
    end: number,
    selectedText: string,
    replacement: string,
    expectedRevision = segment.revision,
  ) {
    const locale = fieldLocale(field);
    const currentText = locale
      ? translationText(segment, locale)
      : segment.arabic_text;
    const nextText =
      currentText.slice(0, start) +
      replacement +
      currentText.slice(end);
    setBusy(true);
    setError("");
    try {
      const updated = await api<LiveSegment>(`/api/v2/segments/${segment.id}`, {
        method: "PATCH",
        body: JSON.stringify({
          expected_revision: expectedRevision,
          ...(locale
            ? { translations: { [locale]: nextText } }
            : { arabic_text: nextText }),
        }),
      });
      setUndo({
        field,
        value: currentText,
        label: `${selectedText} → ${replacement || "deleted"}`,
      });
      onChange(updated);
      setSelection(null);
      setSuggestionResult(null);
      setAsrAlternative(null);
      setFieldEditing(null);
      setFieldEditBase(null);
    } catch (caught) {
      await handleActionError(caught, "Could not apply replacement");
    } finally {
      setBusy(false);
    }
  }

  async function applyInlineEdit() {
    if (!selection) return;
    await applySelectionReplacement(
      selection.field,
      selection.start,
      selection.end,
      selection.text,
      inlineReplacement.trim(),
    );
  }

  function beginFieldEdit(field: SuggestionField) {
    if (fieldEditing === field) return;
    cancelledEdit.current = false;
    editingPause.current = null;
    editingPauseField.current = field;
    suggestionRequest.current += 1;
    setSelection(null);
    setSuggestionResult(null);
    setAsrAlternative(null);
    setFieldEditing(field);
    const locale = fieldLocale(field);
    const sourceText = locale
      ? translationText(segment, locale)
      : segment.arabic_text;
    setFieldDraft(sourceText);
    setFieldEditBase({
      field,
      revision: segment.revision,
      sourceText,
    });
    // Focus is the beginning of a mutation lease. Waiting for the first
    // keystroke allowed a zero-delay publication to win while the browser was
    // already presenting an editable field.
    void pauseForDirectEditing(field).catch(() => undefined);
  }

  function pauseForDirectEditing(field: SuggestionField): Promise<LiveSegment> {
    if (editingPause.current && editingPauseField.current === field) {
      return editingPause.current;
    }
    const shouldPause =
      !segment.published &&
      segment.bundle_status === "review_window" &&
      ["auto_pending", "queued"].includes(segment.stage);
    const request = shouldPause
      ? api<LiveSegment>(`/api/v2/segments/${segment.id}/editing/start`, {
          method: "POST",
          body: JSON.stringify({ expected_revision: segment.revision }),
        })
      : Promise.resolve(segment);
    editingPauseField.current = field;
    editingPause.current = request
      .then((updated) => {
        if (updated.revision !== segment.revision) {
          preserveReviewStateRevision.current = updated.revision;
          onChange(updated);
          setFieldEditBase((current) =>
            current?.field === field
              ? {
                  ...current,
                  revision: updated.revision,
                  sourceText: segmentFieldText(updated, field),
                }
              : current,
          );
        }
        return updated;
      })
      .catch(async (caught) => {
        await handleActionError(caught, "Could not pause automatic publication");
        throw caught;
      });
    return editingPause.current;
  }

  function updateFieldDraft(field: SuggestionField, value: string) {
    if (fieldEditing !== field) beginFieldEdit(field);
    setFieldDraft(value);
    const current = segmentFieldText(segment, field);
    if (" ".concat(value).trim() !== current.trim()) {
      void pauseForDirectEditing(field).catch(() => undefined);
    }
  }

  async function finishTemporaryEditing(working: LiveSegment) {
    if (!working.review_reasons.includes("moderator_editing")) return working;
    const resumed = await api<LiveSegment>(
      `/api/v2/segments/${segment.id}/editing/finish`,
      {
        method: "POST",
        body: JSON.stringify({ expected_revision: working.revision }),
      },
    );
    onChange(resumed);
    return resumed;
  }

  async function saveFieldEdit(): Promise<LiveSegment | null> {
    if (!fieldEditing || cancelledEdit.current) return null;
    const editingField = fieldEditing;
    setBusy(true);
    setError("");
    try {
      const working = editingPause.current
        ? await editingPause.current
        : segment;
      const current = segmentFieldText(working, editingField);
      const replacement = fieldDraft.trim();
      const locale = fieldLocale(editingField);
      const confirmsStoredDraft = Boolean(
        locale &&
          !translationText(working, locale) &&
          working.translation_drafts?.[locale] &&
          replacement === working.translation_drafts[locale],
      );
      if (!replacement || (replacement === current && !confirmsStoredDraft)) {
        const resumed = await finishTemporaryEditing(working);
        setFieldEditing(null);
        setFieldEditBase(null);
        editingPause.current = null;
        editingPauseField.current = null;
        return resumed;
      }
      const updated = await api<LiveSegment>(`/api/v2/segments/${segment.id}`, {
        method: "PATCH",
        body: JSON.stringify({
          expected_revision: working.revision,
          ...(locale
            ? { translations: { [locale]: replacement } }
            : { arabic_text: replacement }),
        }),
      });
      setUndo({
        field: editingField,
        value: current,
        label: t("Direct edit saved"),
      });
      onChange(updated);
      setFieldEditing(null);
      setFieldEditBase(null);
      editingPause.current = null;
      editingPauseField.current = null;
      return updated;
    } catch (caught) {
      await handleActionError(caught, "Could not save");
      return null;
    } finally {
      setBusy(false);
    }
  }

  function cancelFieldEdit() {
    cancelledEdit.current = true;
    const pause = editingPause.current;
    setFieldEditing(null);
    setFieldEditBase(null);
    setFieldDraft("");
    editingPause.current = null;
    editingPauseField.current = null;
    if (pause) {
      void pause
        .then(finishTemporaryEditing)
        .catch(() => undefined)
        .finally(() => {
          cancelledEdit.current = false;
        });
    } else {
      cancelledEdit.current = false;
    }
  }

  async function undoReplacement() {
    if (!undo) return;
    setBusy(true);
    setError("");
    try {
      const locale = fieldLocale(undo.field);
      const updated = await api<LiveSegment>(`/api/v2/segments/${segment.id}`, {
        method: "PATCH",
        body: JSON.stringify({
          expected_revision: segment.revision,
          ...(locale
            ? { translations: { [locale]: undo.value } }
            : { arabic_text: undo.value }),
        }),
      });
      onChange(updated);
      setUndo(null);
    } catch (caught) {
      await handleActionError(caught, "Could not undo");
    } finally {
      setBusy(false);
    }
  }

  async function publish() {
    setBusy(true);
    setError("");
    try {
      const updated = await api<LiveSegment>(
        `/api/v2/segments/${segment.id}/publish`,
        {
          method: "POST",
          body: JSON.stringify({ expected_revision: segment.revision }),
        },
      );
      onChange(updated);
    } catch (caught) {
      await handleActionError(caught, "Could not publish");
    } finally {
      setBusy(false);
    }
  }

  async function retryTranslations(locale?: TargetLocale) {
    setBusy(true);
    setError("");
    try {
      const updated = await api<LiveSegment>(
        `/api/v2/segments/${segment.id}/translations/retry`,
        {
          method: "POST",
          body: JSON.stringify({
            expected_revision: segment.revision,
            locales: locale ? [locale] : [],
          }),
        },
      );
      onChange(updated);
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Could not retry translation",
      );
    } finally {
      setBusy(false);
    }
  }

  async function saveManualTranslation(locale: TargetLocale) {
    const text = (translations[locale] ?? "").trim();
    if (!text) return;
    setBusy(true);
    setError("");
    try {
      const updated = await api<LiveSegment>(`/api/v2/segments/${segment.id}`, {
        method: "PATCH",
        body: JSON.stringify({
          expected_revision: segment.revision,
          translations: { [locale]: text },
        }),
      });
      onChange(updated);
      setManualTranslationLocale(null);
    } catch (caught) {
      await handleActionError(caught, "Could not save translation");
    } finally {
      setBusy(false);
    }
  }

  async function cancelTranslation(locale: TargetLocale) {
    setBusy(true);
    setError("");
    try {
      const updated = await api<LiveSegment>(
        `/api/v2/segments/${segment.id}/translations/cancel`,
        {
          method: "POST",
          body: JSON.stringify({
            expected_revision: segment.revision,
            locales: [locale],
          }),
        },
      );
      onChange(updated);
    } catch (caught) {
      await handleActionError(caught, "Could not cancel translation");
    } finally {
      setBusy(false);
    }
  }

  async function loadHistory() {
    const open = !historyOpen;
    setHistoryOpen(open);
    if (!open || revisions) return;
    try {
      setRevisions(
        await api<SegmentRevision[]>(
          `/api/v2/segments/${segment.id}/revisions`,
        ),
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not load history");
    }
  }

  async function beginFullEdit() {
    const base = segment;
    setArabic(base.arabic_text);
    setTranslations(
      Object.fromEntries(
        targetLocales.map((locale) => [
          locale,
          translationText(base, locale),
        ]),
      ),
    );
    setEditBase(base);
    setEditing(true);
  }

  async function restoreRevision(sourceRevision: number) {
    setBusy(true);
    setError("");
    try {
      const updated = await api<LiveSegment>(
        `/api/v2/segments/${segment.id}/revisions/restore`,
        {
          method: "POST",
          body: JSON.stringify({
            expected_revision: segment.revision,
            source_revision: sourceRevision,
          }),
        },
      );
      onChange(updated);
      setHistoryOpen(false);
      setRevisions(null);
    } catch (caught) {
      await handleActionError(caught, "Could not restore revision");
    } finally {
      setBusy(false);
    }
  }

  async function acceptReference(
    kind: "quran" | "hadith",
    reference: string,
    action: "accept_citation" | "replace_with_canonical",
  ) {
    setBusy(true);
    setError("");
    try {
      const updated = await api<LiveSegment>(
        `/api/v2/segments/${segment.id}/references/accept`,
        {
          method: "POST",
          body: JSON.stringify({
            expected_revision: segment.revision,
            kind,
            reference,
            action,
          }),
        },
      );
      onChange(updated);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not accept citation");
    } finally {
      setBusy(false);
    }
  }

  async function searchSelectedReference(kind: "quran" | "hadith") {
    if (!selection || selection.field !== "arabic") return;
    const selectedRange = { start: selection.start, end: selection.end };
    setBusy(true);
    setError("");
    try {
      const saved = fieldEditing ? await saveFieldEdit() : segment;
      if (!saved) return;
      const result = await api<ReferenceSearchResponse>(
        `/api/v2/segments/${segment.id}/references/search`,
        {
          method: "POST",
          body: JSON.stringify({
            expected_revision: saved.revision,
            kind,
            start_char: selectedRange.start,
            end_char: selectedRange.end,
          }),
        },
      );
      onChange(result.segment);
      setSelection(null);
      setSuggestionResult(null);
      if (result.matches.length > 0) {
        setSelectedReference(result.matches[0]);
      } else {
        setError(
          kind === "quran"
            ? t("No Quran match was found for the selected text.")
            : t("No Hadith match was found for the selected text."),
        );
      }
    } catch (caught) {
      await handleActionError(caught, "Could not search the reference library");
    } finally {
      setBusy(false);
    }
  }

  async function discardCaption() {
    const prompt = segment.published
      ? t("Remove this caption from the audience and history?")
      : t("Discard this caption and continue with the next one?");
    if (!window.confirm(prompt)) return;
    setBusy(true);
    setError("");
    try {
      const discardAtRevision = (revision: number) =>
        api<void>(`/api/v2/segments/${segment.id}/discard`, {
          method: "POST",
          body: JSON.stringify({ expected_revision: revision }),
        });
      try {
        await discardAtRevision(segment.revision);
      } catch (caught) {
        const message = caught instanceof Error ? caught.message : "";
        if (!/revision conflict|expected revision/i.test(message)) throw caught;
        // Reference hydration can finish between the click and this request.
        // Discard is an explicit destructive choice already confirmed by the
        // reviewer, so one retry against the latest metadata revision avoids
        // presenting a misleading multi-moderator conflict.
        const latest = await api<LiveSegment>(
          `/api/v2/segments/${segment.id}`,
        );
        await discardAtRevision(latest.revision);
      }
      onDiscard(segment.id);
    } catch (caught) {
      await handleActionError(caught, "Could not discard caption");
    } finally {
      setBusy(false);
    }
  }

  const transcriptionAlternatives = asrWordAlternatives(
    segment.arabic_text,
    segment.asr_candidates,
    segment.verification_status === "review_required" || segment.verification_provider === "moderator",
  );
  const visibleReviewReasons = advanced
    ? segment.review_reasons
    : segment.review_reasons.filter(
        (reason) =>
          !reason.startsWith("asr_") || transcriptionAlternatives.length === 0,
      );
  const hasWarningDraft = targetLocales.some(
    (locale) =>
      Boolean(segment.translation_drafts?.[locale]) &&
      !translationText(segment, locale),
  );

  const primaryReviewPrompt =
    segment.source_status === "provisional"
      ? t("Finalizing text…")
    : segment.review_reasons.includes("moderator_editing")
      ? t("Editing in progress")
      : segment.stage === "assembling"
      ? t("Listening for the rest of this thought")
      : segment.stage === "translating"
      ? t("Waiting for translation · {{seconds}}s", {
          seconds: elapsedSeconds,
        })
      : segment.stage === "auto_pending" && pointerInside
        ? t("Paused while you read · {{seconds}}s left", {
            seconds: autoPublishSeconds ?? 0,
          })
      : segment.stage === "auto_pending"
        ? t("Publishes automatically in {{seconds}}s", {
            seconds: autoPublishSeconds ?? 0,
          })
        : segment.stage === "queued" && segment.auto_publish_at
          ? t("Automatic publication is ready and waiting in order")
      : segment.review_reasons.some((reason) => reason.startsWith("asr_")) &&
          transcriptionAlternatives.length > 0
        ? t("Check the highlighted word")
        : segment.review_reasons.includes("sacred_text_candidate") ||
            segment.review_reasons.includes(
              "embedded_quran_requires_review",
            ) ||
            segment.review_reasons.includes("hadith_requires_review")
          ? t("Check the reference match")
          : hasWarningDraft
            ? t("Review the warning or publish the visible translation")
          : targetLocales.some(
                (locale) =>
                  !translationText(segment, locale) &&
                  translationFailed(segment, locale),
              )
            ? t("Fix the failed translation")
            : canPublish
              ? t("Check and publish")
              : t("Waiting for an earlier caption");
  const selectedWordCount = selection
    ? tokenSpans(
        sourceTextForField(selection.field).slice(
          selection.start,
          selection.end,
        ),
        selection.field,
      ).length
    : 0;
  const readyForPrimaryActions =
    !segment.published &&
    ["auto_pending", "queued", "review_required"].includes(segment.stage);
  const canHoldAutoPublish =
    (!segment.published && !segment.review_reasons.includes("moderator_hold") && segment.bundle_status === "preparing") ||
    segment.review_reasons.includes("moderator_editing") ||
    (segment.bundle_status === "review_window" &&
      (segment.stage === "auto_pending" ||
        (segment.stage === "queued" && Boolean(segment.auto_publish_at))));
  // The review window is already a correction surface. Starting an edit calls
  // holdForReview() before changing text, so hiding the controls until after a
  // separate Hold click only wastes the reviewer's limited countdown time.
  const correctionToolsAvailable =
    segment.source_status === "ready" ||
    segment.bundle_status === "review_window" ||
    segment.bundle_status === "held" ||
    segment.published;
  const visibleReferences = segment.references.filter(
    (reference) =>
      reference.accepted ||
      reference.display_verified ||
      correctionToolsAvailable ||
      advanced,
  );

  return (
    <article
      className={`segment-card stage-${segment.stage} source-${segment.source_status}`}
      onMouseEnter={() => setPointerInside(true)}
      onMouseLeave={() => setPointerInside(false)}
    >
      <header className="segment-card__header">
        <div className="review-card-status">
          <div>
            <span className="stage-label">
              {segment.source_status === "provisional"
                ? t("Finalizing text")
                : segment.stage === "queued"
                ? segment.auto_publish_at
                  ? t("Auto-publish ready")
                  : t("ready")
                : segment.stage === "auto_pending"
                  ? t("Auto-publish pending")
                : segment.stage === "review_required"
                  ? t("review required")
                  : segment.stage === "published"
                    ? t("published")
                    : segment.stage === "assembling"
                      ? t("Completing thought")
                    : segment.stage === "translating"
                      ? t("Translating")
                      : segment.stage === "final"
                        ? t("final")
                        : segment.stage.replaceAll("_", " ")}
            </span>
            {!segment.published && queuePosition && (
              <span className="queue-position">
                {t("Queue {{position}}", { position: queuePosition })}
              </span>
            )}
          </div>
          {!segment.published && (
            <>
              <strong className="review-card-prompt">{primaryReviewPrompt}</strong>
              <small className="review-card-help">
                {segment.source_status === "provisional"
                  ? t("The caption will remain visible while it is finalized")
                  : correctionToolsAvailable
                  ? t("Edit directly or select a phrase for tools")
                  : t("Hold to make corrections before publication")}
              </small>
            </>
          )}
          {advanced && (
            <div className="segment-diagnostics" dir="ltr">
              <span className="muted">
                {segment.asr_latency_ms ? `ASR ${segment.asr_latency_ms}ms · ` : ""}
                {targetLocales.map((locale) => {
                  const latency = segment.translation_latencies_ms?.[locale];
                  return latency ? `${locale.toUpperCase()} ${latency}ms · ` : "";
                })}
                {t("Revision {{revision}}", { revision: segment.revision })}
              </span>
              <span className="muted">
                {t("Verification")}: {t(
                  segment.verification_status === "confirmed"
                    ? "Confirmed"
                    : segment.verification_status === "replaced"
                      ? "Specialist wording used"
                      : segment.verification_status === "timed_out"
                        ? "Streaming result used"
                        : segment.verification_status === "review_required"
                          ? "Review required"
                          : "Pending",
                )}
                {segment.boundary_kind && (
                  <> · {t("Boundary")}: {t(
                    segment.boundary_kind === "natural"
                      ? "Natural"
                      : segment.boundary_kind === "soft"
                        ? "Best soft break"
                        : "Emergency safeguard",
                  )}{segment.boundary_confidence != null
                    ? ` ${Math.round(segment.boundary_confidence * 100)}%`
                    : ""}</>
                )}
              </span>
            </div>
          )}
        </div>
        {readyForPrimaryActions && !editing && (
          <div className="review-primary-actions">
            {canHoldAutoPublish && (
              <button
                className="button button--primary review-hold-button"
                disabled={busy}
                onClick={() => void holdForReview()}
                title={t(earlyOutput ? "Holding stops future updates; text already broadcast remains visible." : "Stop automatic publication so this caption can be corrected")}
              >
                {t("Hold for review")}
              </button>
            )}
            {!canHoldAutoPublish && correctionToolsAvailable && (
              <>
                <button
                  className="button button--primary review-publish-button"
                  disabled={
                    busy ||
                    !canPublish ||
                    targetLocales.some(
                      (locale) => !translationDisplayText(segment, locale),
                    )
                  }
                  onClick={publish}
                  title={
                    canPublish
                      ? hasWarningDraft
                        ? t("Publish the visible translation without changes")
                        : t("Publish this caption")
                      : t("Review and publish the earlier caption first")
                  }
                >
                  {canPublish
                    ? hasWarningDraft
                      ? t("Publish as shown")
                      : t("Publish next")
                    : t("Waiting in order")}
                </button>
                <button
                  className="button button--danger"
                  disabled={busy}
                  onClick={discardCaption}
                >
                  {t("Discard caption")}
                </button>
              </>
            )}
          </div>
        )}
      </header>
      {editing ? (
        <div className="edit-stack">
          <label>
            {t("Arabic")}
            <textarea
              dir="rtl"
              lang="ar"
              value={arabic}
              onChange={(event) => setArabic(event.target.value)}
            />
          </label>
          {targetLocales.map((locale) => (
            <label key={locale}>
              {t(localeLabels[locale])}
              <textarea
                lang={locale}
                dir="ltr"
                value={translations[locale] ?? ""}
                onChange={(event) =>
                  setTranslations((current) => ({
                    ...current,
                    [locale]: event.target.value,
                  }))
                }
              />
            </label>
          ))}
        </div>
      ) : (
        <>
          <section className="review-field review-field--arabic">
            <header>
              <span>{t("Arabic")}</span>
              {correctionToolsAvailable && !segment.published && (
                <small>{t("Click in the text to edit directly")}</small>
              )}
            </header>
            {!segment.published ? (
              <DirectCaptionEditor
                ariaLabel={t("Arabic")}
                asrAlternatives={transcriptionAlternatives}
                className="segment-arabic"
                dir="rtl"
                disabled={busy || !correctionToolsAvailable}
                fallback={segment.arabic_text}
                lang="ar"
                onActivate={() => beginFieldEdit("arabic")}
                onAlternative={(alternative) => {
                  suggestionRequest.current += 1;
                  setMoreAlternatives(false);
                  setSelection(null);
                  setSuggestionResult(null);
                  setAsrAlternative(alternative);
                }}
                onCancel={cancelFieldEdit}
                onCommit={() => void saveFieldEdit()}
                onDraft={(value) => {
                  setAsrAlternative(null);
                  updateFieldDraft("arabic", value);
                }}
                onSelection={(start, end, text) =>
                  void loadSuggestions("arabic", start, end, text)
                }
                references={segment.references}
                runs={segment.text_runs}
              />
            ) : (
              <TypedCaption
                className="segment-arabic reviewable-text"
                dir="rtl"
                fallback={segment.arabic_text}
                lang="ar"
                references={segment.references}
                runs={segment.text_runs}
              />
            )}
          </section>
          {asrAlternative && correctionToolsAvailable && (
            <section
              aria-label={t("Transcription alternative")}
              className="asr-alternative-popover"
            >
              <header>
                <span>{t("Possible wording")}</span>
                <button
                  aria-label={t("Close")}
                  className="text-button"
                  onClick={() => setAsrAlternative(null)}
                  type="button"
                >
                  ×
                </button>
              </header>
              <p dir="rtl" lang="ar">{asrAlternative.current}</p>
              <div>
                {asrAlternative.choices.slice(0, moreAlternatives ? undefined : 1).map((choice) => (
                  <button
                    className="button button--quiet"
                    disabled={busy}
                    key={`${choice.provider}:${choice.replacement}`}
                    onClick={() =>
                      void applySelectionReplacement(
                        "arabic",
                        asrAlternative.start,
                        asrAlternative.end,
                        asrAlternative.current,
                        choice.replacement,
                      )
                    }
                    type="button"
                  >
                    <span dir="rtl" lang="ar">
                      {choice.replacement || t("Remove this word")}
                    </span>
                    {advanced && <small>{choice.provider}</small>}
                  </button>
                ))}
                {!moreAlternatives && asrAlternative.choices.length > 1 && <button type="button" className="text-button" onClick={() => setMoreAlternatives(true)}>{t("More alternatives")}</button>}
              </div>
            </section>
          )}
          {visibleReferences.length > 0 && (
            <ReferenceReviewPanel
              advanced={advanced}
              key={`reference-review:${segment.id}`}
              onOpen={setSelectedReference}
              references={visibleReferences}
            />
          )}
          <div className="segment-translations">
            {targetLocales.map((locale) => {
              const acceptedText = translationText(segment, locale);
              const draftText = segment.translation_drafts?.[locale] ?? "";
              const text = acceptedText || draftText;
              const isReviewableDraft = Boolean(draftText && !acceptedText);
              const output = outputs.find((item) => item.locale === locale);
              const draftWarnings = segment.translation_warnings?.[locale] ?? [];
              const field: SuggestionField =
                locale === "de" ? "translation_de" : "translation_en";
              return (
                <section
                  className={`segment-translation review-field ${
                    isReviewableDraft ? "is-reviewable-draft" : ""
                  }`}
                  key={locale}
                >
                  <header>
                    <span className="translation-language">
                      {t(localeLabels[locale])}
                    </span>
                    {isReviewableDraft ? (
                      <small className="translation-draft-label">
                        {t("Check this translation")}
                      </small>
                    ) : output && segment.bundle_status === "preparing" ? (
                      <small role="status">{t("Updating")}</small>
                    ) : text && segment.bundle_status === "preparing" ? (
                      <small role="status">{t("Updating")}</small>
                    ) : correctionToolsAvailable && !segment.published && text ? (
                      <small>{t("Click in the text to edit directly")}</small>
                    ) : null}
                  </header>
                  {text ? (
                    correctionToolsAvailable && !segment.published ? (
                      <DirectCaptionEditor
                        ariaLabel={t(localeLabels[locale])}
                        className="reviewable-text"
                        dir="ltr"
                        disabled={busy}
                        fallback={text}
                        lang={locale}
                        onActivate={() => beginFieldEdit(field)}
                        onCancel={cancelFieldEdit}
                        onCommit={() => void saveFieldEdit()}
                        onDraft={(value) => updateFieldDraft(field, value)}
                        onSelection={(start, end, selectedText) =>
                          void loadSuggestions(field, start, end, selectedText)
                        }
                        references={segment.references}
                        runs={segment.translation_runs?.[locale]}
                      />
                    ) : (
                      <TypedCaption
                        className="reviewable-text"
                        dir="ltr"
                        fallback={text}
                        lang={locale}
                        references={segment.references}
                        runs={segment.translation_runs?.[locale]}
                      />
                    )
                  ) : (
                      <p className="reviewable-text" lang={locale} dir="ltr">
                        <>
                          <span
                            className={`translation-state ${
                              translationFailed(segment, locale)
                                ? "is-failed"
                                : ""
                            }`}
                          >
                            {missingTranslationLabel(
                              segment,
                              locale,
                              t(localeLabels[locale]),
                              t,
                            )}
                          </span>
                          {segment.translation_errors?.[locale] && (
                            <small className="translation-error-detail">
                              {translationErrorLabel(
                                segment.translation_errors[locale]!,
                                t,
                              )}
                            </small>
                          )}
                          {correctionToolsAvailable && (
                            <span className="translation-inline-actions translation-recovery-actions">
                            {segment.stage === "translating" ? (
                              <button
                                className="text-button"
                                disabled={busy}
                                onClick={() => cancelTranslation(locale)}
                                type="button"
                              >
                                {t("Cancel {{language}}", {
                                  language: t(localeLabels[locale]),
                                })}
                              </button>
                            ) : translationFailed(segment, locale) ? (
                              <>
                                <button
                                  className="button button--primary button--small"
                                  disabled={busy}
                                  onClick={() => retryTranslations(locale)}
                                  type="button"
                                >
                                  {t("Retry {{language}}", {
                                    language: t(localeLabels[locale]),
                                  })}
                                </button>
                                <button
                                  className="button button--quiet button--small"
                                  disabled={busy}
                                  onClick={() => setManualTranslationLocale(locale)}
                                  type="button"
                                >
                                  {t("Enter translation manually")}
                                </button>
                              </>
                            ) : null}
                            </span>
                          )}
                          {manualTranslationLocale === locale && (
                            <span className="manual-translation-entry">
                              <textarea
                                autoFocus
                                dir="ltr"
                                lang={locale}
                                onChange={(event) =>
                                  setTranslations((current) => ({
                                    ...current,
                                    [locale]: event.target.value,
                                  }))
                                }
                                placeholder={t("Enter {{language}} translation", {
                                  language: t(localeLabels[locale]),
                                })}
                                value={translations[locale] ?? ""}
                              />
                              <span>
                                <button
                                  className="button button--primary button--small"
                                  disabled={busy || !(translations[locale] ?? "").trim()}
                                  onClick={() => saveManualTranslation(locale)}
                                  type="button"
                                >
                                  {t("Save translation")}
                                </button>
                                <button
                                  className="button button--quiet button--small"
                                  disabled={busy}
                                  onClick={() => setManualTranslationLocale(null)}
                                  type="button"
                                >
                                  {t("Cancel")}
                                </button>
                              </span>
                            </span>
                          )}
                        </>
                      </p>
                  )}
                  {isReviewableDraft && (
                    <div className="translation-draft-notice" role="status">
                      <span>
                        {draftWarnings.length > 0
                          ? draftWarnings.map((warning) =>
                              t(
                                warning.code === "missing_name"
                                  ? "Check that the name is preserved"
                                  : warning.code === "missing_number"
                                    ? "Check that the number is preserved"
                                    : warning.code === "missing_negation"
                                      ? "Check that the negation is preserved"
                                      : "Check that the grammatical role is preserved",
                              ),
                            ).join(" · ")
                          : t("This draft needs reviewer confirmation")}
                      </span>
                      <button
                        className="button button--quiet button--small"
                        disabled={busy || segment.stage === "translating"}
                        onClick={() => retryTranslations(locale)}
                        type="button"
                      >
                        {segment.stage === "translating"
                          ? t("Repairing translation…")
                          : t("Repair translation")}
                      </button>
                    </div>
                  )}
                </section>
              );
            })}
          </div>
        </>
      )}

      {(selection || suggestionsBusy) && !editing && (
        <section
          aria-label={t("Correction options")}
          aria-live="polite"
          className="suggestion-panel correction-tray"
        >
          <header>
            <div>
              <span>
                {selection?.field === "arabic"
                  ? t("Arabic correction")
                  : t("{{language}} correction", {
                      language: t(
                        localeLabels[
                          fieldLocale(
                            selection?.field ?? "translation_en",
                          ) ?? "en"
                        ],
                      ),
                    })}
              </span>
              <strong dir={selection?.field === "arabic" ? "rtl" : "ltr"}>
                {selection?.text}
              </strong>
            </div>
            <button
              type="button"
              aria-label={t("Close alternatives")}
              onClick={() => {
                suggestionRequest.current += 1;
                setSelection(null);
                setSuggestionResult(null);
                setSuggestionsBusy(false);
              }}
            >
              ×
            </button>
          </header>
          {selection && (
            <div className="selection-tools">
              <div className="selection-expander">
                <button
                  type="button"
                  disabled={!canExpand("previous") || suggestionsBusy}
                  onClick={() => void expandSelection("previous")}
                  aria-label={t("Add previous word")}
                  title={t("Add previous word")}
                >
                  {selection.field === "arabic" ? "→" : "←"}
                </button>
                <span>
                  {selectedWordCount === 1
                    ? t("One word selected")
                    : t("{{count}} words selected", {
                        count: selectedWordCount,
                      })}
                </span>
                <button
                  type="button"
                  disabled={!canExpand("next") || suggestionsBusy}
                  onClick={() => void expandSelection("next")}
                  aria-label={t("Add next word")}
                  title={t("Add next word")}
                >
                  {selection.field === "arabic" ? "←" : "→"}
                </button>
              </div>
              <div className="correction-input-row">
                <input
                  aria-label={t("Type a replacement")}
                  autoFocus
                  dir={selection.field === "arabic" ? "rtl" : "ltr"}
                  onChange={(event) => setInlineReplacement(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") {
                      event.preventDefault();
                      void applyInlineEdit();
                    }
                  }}
                  value={inlineReplacement}
                />
                <button
                  className="button button--primary button--small"
                  disabled={
                    busy ||
                    !inlineReplacement.trim() ||
                    inlineReplacement.trim() === selection.text
                  }
                  onClick={() => void applyInlineEdit()}
                  type="button"
                >
                  {t("Replace")}
                </button>
              </div>
            </div>
          )}
          {selection?.field === "arabic" && moreAlternatives && (
            <div className="sacred-selection-actions" role="group" aria-label={t("Mark selected text")}>
              <span>{t("Search selected text as")}</span>
              <button
                className="button button--quiet button--small"
                disabled={busy || selectedWordCount < 3}
                onClick={() => void searchSelectedReference("quran")}
                type="button"
              >
                <span aria-hidden="true">۞</span> {t("Quran")}
              </button>
              <button
                className="button button--quiet button--small"
                disabled={busy || selectedWordCount < 4}
                onClick={() => void searchSelectedReference("hadith")}
                type="button"
              >
                <span aria-hidden="true">◆</span> {t("Hadith")}
              </button>
            </div>
          )}
          {suggestionsBusy ? (
            <p className="suggestion-loading">{t("Finding contextual alternatives…")}</p>
          ) : suggestionResult && suggestionResult.suggestions.length > 0 ? (
            <div className="suggestion-options">
              {suggestionResult.suggestions.slice(0, moreAlternatives ? undefined : 2).map((suggestion, index) => (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => applySuggestion(suggestion)}
                  key={`${suggestion.source}:${suggestion.replacement}`}
                >
                  <kbd>{index + 1}</kbd>
                  <span>
                    <strong
                      dir={suggestionResult.field === "arabic" ? "rtl" : "ltr"}
                    >
                      {suggestion.replacement}
                    </strong>
                    {advanced && (
                      <small>
                        {t(sourceLabels[suggestion.source])} · {t(suggestion.reason)}
                      </small>
                    )}
                    {moreAlternatives && <em
                      className="suggestion-preview"
                      dir={
                        suggestionResult.field === "arabic"
                          ? "rtl"
                          : "ltr"
                      }
                    >
                      {suggestionPreview(suggestion)}
                    </em>}
                  </span>
                </button>
              ))}
            </div>
          ) : (
            <div className="suggestion-empty">
              <p>{t("No useful text-only alternatives were found for this word.")}</p>
              <button
                className="button button--quiet button--small"
                type="button"
                disabled={
                  !selection ||
                  !inlineReplacement.trim() ||
                  inlineReplacement.trim() === selection.text
                }
                onClick={() => void applyInlineEdit()}
              >
                {t("Replace")}
              </button>
            </div>
          )}
          {selection && <div className="correction-secondary-actions">
            <button type="button" className="text-button" onClick={() => setMoreAlternatives((value) => !value)}>{t("More alternatives")}</button>
            {moreAlternatives && selection.field !== "arabic" && <button type="button" className="text-button" disabled={suggestionsBusy}
              onClick={() => void loadSuggestions(selection.field, selection.start, selection.end, selection.text, true)}>{t("Find another wording")}</button>}
          </div>}
          {advanced && (
            <footer>
              {t("Text candidates only. Verify sacred wording against the reference candidate.")}
            </footer>
          )}
        </section>
      )}

      {visibleReviewReasons.length > 0 &&
        (correctionToolsAvailable || advanced) && (
        <details className="review-checks" open={advanced}>
          <summary>
            {t("{{count}} review checks", {
              count: visibleReviewReasons.length,
            })}
          </summary>
          <div className="reason-list">
            {visibleReviewReasons.map((reason) => (
              <span key={reason}>
                {t(reasonLabels[reason] ?? reason.replaceAll("_", " "))}
              </span>
            ))}
          </div>
        </details>
      )}

      {conflict && (
        <section className="revision-conflict" role="alert">
          <header>
            <strong>{t("Another moderator changed this caption")}</strong>
            <span>{t("Compare both versions before choosing what to keep.")}</span>
          </header>
          <div>
            <article>
              <span>{t("Your version")}</span>
              <p dir="rtl" lang="ar">{arabic}</p>
            </article>
            <article>
              <span>{t("Latest saved version")}</span>
              <p dir="rtl" lang="ar">{conflict.arabic_text}</p>
            </article>
          </div>
          <footer>
            <button
              className="button button--primary button--small"
              disabled={busy}
              onClick={() => save(conflict.revision, conflict)}
            >
              {t("Keep my version")}
            </button>
            <button
              className="button button--quiet button--small"
              onClick={() => {
                onChange(conflict);
                setArabic(conflict.arabic_text);
                setTranslations(conflict.translations);
                setConflict(null);
                setEditing(false);
                setEditBase(null);
              }}
            >
              {t("Use latest version")}
            </button>
            <button
              className="button button--quiet button--small"
              onClick={() => {
                setEditBase(conflict);
                setConflict(null);
                setEditing(true);
              }}
            >
              {t("Continue merging")}
            </button>
          </footer>
        </section>
      )}

      {historyOpen && (
        <section className="revision-history">
          <header>
            <strong>{t("Caption history")}</strong>
            <span>{t("Restore an earlier wording without losing the audit trail.")}</span>
          </header>
          {revisions === null ? (
            <p>{t("Loading history…")}</p>
          ) : revisions.length <= 1 ? (
            <p>{t("No earlier wording is available.")}</p>
          ) : (
            <div>
              {revisions.slice(1, 8).map((revision) => (
                <article key={revision.revision}>
                  <span>
                    {t("Revision {{revision}}", {
                      revision: revision.revision,
                    })}
                  </span>
                  <p dir="rtl" lang="ar">{revision.arabic_text}</p>
                  <button
                    className="text-button"
                    disabled={busy}
                    onClick={() => restoreRevision(revision.revision)}
                  >
                    {t("Restore this wording")}
                  </button>
                </article>
              ))}
            </div>
          )}
        </section>
      )}

      {error && <p className="inline-error" dir="auto">{translateRuntimeText(error, t)}</p>}
      <footer className="segment-actions">
        {editing ? (
          <>
            <button
              className="button button--primary"
              disabled={busy}
              onClick={() => save()}
            >
              {t("Save revision")}
            </button>
            <button
              className="button button--quiet"
              onClick={() => {
                setEditing(false);
                setEditBase(null);
              }}
            >
              {t("Cancel")}
            </button>
          </>
        ) : correctionToolsAvailable ? (
          <>
            {undo && (
              <button
                className="button button--quiet button--small"
                disabled={busy}
                onClick={undoReplacement}
                title={undo.label}
              >
                {t("Undo replacement")}
              </button>
            )}
            <details className="review-more-actions">
              <summary>{t("More actions")}</summary>
              <div>
                <button
                  className="button button--quiet button--small"
                  disabled={busy}
                  onClick={() => beginFullEdit()}
                >
                  {t("Edit full caption")}
                </button>
                <button
                  className="button button--quiet button--small"
                  disabled={busy}
                  onClick={loadHistory}
                >
                  {historyOpen ? t("Hide history") : t("History")}
                </button>
                {segment.published && (
                  <button
                    className="button button--danger button--small"
                    disabled={busy}
                    onClick={discardCaption}
                  >
                    {t("Remove published caption")}
                  </button>
                )}
              </div>
            </details>
          </>
        ) : null}
      </footer>
      <ReferenceSourceDrawer
        advanced={advanced}
        busy={busy}
        canApply={Boolean(
          selectedReference &&
          !selectedReference.accepted &&
          segment.bundle_status === "held" &&
          selectedReference.canonical_replacement_text &&
          selectedReference.start_char != null &&
          selectedReference.end_char != null
        )}
        onApply={(reference) => {
          setSelectedReference(null);
          void acceptReference(
            reference.kind,
            reference.reference,
            "replace_with_canonical",
          );
        }}
        onClose={() => setSelectedReference(null)}
        reference={selectedReference}
        targetLocales={targetLocales}
      />
    </article>
  );
}

// Re-render only when this card's own props change, not on every studio
// render (telemetry, video position, unrelated segments).
export const SegmentCard = memo(SegmentCardView);
