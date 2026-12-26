import type {
  CaptionTextRun,
  LiveReference,
  LiveSegment,
  TargetLocale,
} from "./types";

export interface AudienceCue {
  id: string;
  segmentId: string;
  index: number;
  count: number;
  arabicText: string;
  arabicRuns: CaptionTextRun[];
  translations: Partial<Record<TargetLocale, string>>;
  translationRuns: Partial<Record<TargetLocale, CaptionTextRun[]>>;
  references: LiveReference[];
  durationMs: number;
}

interface TextRange {
  start: number;
  end: number;
}

interface WordSpan extends TextRange {
  text: string;
}

const strongPunctuationEnd = /[.!?…;؛؟][)}»”'"]*$/u;
const softPunctuationEnd = /[,،][)}»”'"]*$/u;
const parentheticalEnd = /[)）][»”'"]*$/u;
const arabicLetter = /\p{Script=Arabic}/u;
const minimumNaturalCueWords = 14;
const minimumDiscourseCueWords = 10;
const minimumSoftCueWords = 20;
const targetCueWords = 28;
const targetCueCharacters = 175;

const arabicDiscourseOpeners = new Set([
  "ثم",
  "اما",
  "فاما",
  "ولكن",
  "قال",
  "وقال",
  "فقال",
  "اخبر",
  "واخبر",
  "فاخبر",
  "ذكر",
  "وذكر",
  "فذكر",
  "اضاف",
  "واضاف",
  "فاضاف",
  "بين",
  "وبين",
  "فبين",
  "اوضح",
  "واوضح",
  "فاوضح",
  "تابع",
  "وتابع",
  "فتابع",
  "اشهد",
  "واشهد",
  "فاشهد",
  "نشهد",
  "ونشهد",
  "فنشهد",
  "جعل",
  "وجعل",
  "فجعل",
  "وهبنا",
  "ووهبنا",
  "فوهبنا",
  "خلق",
  "وخلق",
  "فخلق",
  "رزق",
  "ورزق",
  "فرزق",
  "اوحي",
  "واوحي",
  "فاوحي",
  "نحمده",
  "نعوذ",
  "ونعوذ",
  "اللهم",
  "ايها",
  "يا",
  "نعم",
  "ومن",
  "فمن",
]);

function normalizedArabicToken(token: string): string {
  return token
    .normalize("NFKD")
    .replace(/[\u064b-\u065f\u0670\u06d6-\u06ed]/g, "")
    .replace(/[إأآٱ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/ة/g, "ه")
    .replace(/[^\p{Script=Arabic}\p{L}\p{N}]/gu, "");
}

function isMostlyArabic(text: string): boolean {
  const letters = Array.from(text).filter((character) => /\p{L}/u.test(character));
  if (!letters.length) return false;
  return letters.filter((character) => arabicLetter.test(character)).length /
    letters.length >= 0.55;
}

function isArabicDiscourseBoundary(
  tokens: WordSpan[],
  index: number,
  chunkStart: number,
): boolean {
  if (index <= chunkStart) return false;
  const opener = normalizedArabicToken(tokens[index].text);
  if (!arabicDiscourseOpeners.has(opener)) return false;
  const precedingWords = index - chunkStart;
  if (precedingWords < minimumDiscourseCueWords) return false;
  // A short, already-punctuated sentence is easier to read together with its
  // continuation than as a tiny card of its own.
  if (
    precedingWords < minimumNaturalCueWords &&
    strongPunctuationEnd.test(tokens[index - 1]?.text ?? "")
  ) {
    return false;
  }
  return true;
}

function words(text: string): WordSpan[] {
  return Array.from(text.matchAll(/\S+/gu), (match) => ({
    start: match.index ?? 0,
    end: (match.index ?? 0) + match[0].length,
    text: match[0],
  }));
}

function naturalTokenCuts(tokens: WordSpan[], text: string): number[] {
  const arabic = isMostlyArabic(text);
  const cuts: number[] = [];
  let chunkStart = 0;
  for (let index = 0; index < tokens.length - 1; index += 1) {
    if (arabic && isArabicDiscourseBoundary(tokens, index, chunkStart)) {
      cuts.push(index);
      chunkStart = index;
    }
    const wordCount = index - chunkStart + 1;
    const charCount = tokens[index].end - tokens[chunkStart].start;
    const nextArabic = normalizedArabicToken(tokens[index + 1].text);
    if (
      (strongPunctuationEnd.test(tokens[index].text) &&
        wordCount >= minimumNaturalCueWords) ||
      (parentheticalEnd.test(tokens[index].text) && wordCount >= 6) ||
      (softPunctuationEnd.test(tokens[index].text) &&
        wordCount >= minimumSoftCueWords &&
        !["لكن", "ولكن", "بل"].includes(nextArabic)) ||
      wordCount >= targetCueWords ||
      charCount >= targetCueCharacters
    ) {
      cuts.push(index + 1);
      chunkStart = index + 1;
    }
  }
  return Array.from(new Set(cuts)).sort((left, right) => left - right);
}

function naturalCueCount(text: string): number {
  const tokens = words(text);
  if (!tokens.length) return 1;
  return naturalTokenCuts(tokens, text).length + 1;
}

function semanticTokenCuts(tokens: WordSpan[], text: string): number[] {
  const cuts: number[] = [];
  const arabic = isMostlyArabic(text);
  let chunkStart = 0;
  tokens.forEach((token, index) => {
    if (index >= tokens.length - 1) return;
    if (
      arabic &&
      /^[\[(（]/u.test(token.text) &&
      index > chunkStart
    ) {
      cuts.push(index);
      chunkStart = index;
    }
    const semanticOpener = normalizedArabicToken(token.text);
    if (
      arabic &&
      index - chunkStart >= 2 &&
      arabicDiscourseOpeners.has(semanticOpener)
    ) {
      cuts.push(index);
      chunkStart = index;
    }
    const wordCount = index - chunkStart + 1;
    const nextArabic = normalizedArabicToken(tokens[index + 1].text);
    if (
      strongPunctuationEnd.test(token.text) ||
      parentheticalEnd.test(token.text) ||
      (softPunctuationEnd.test(token.text) &&
        wordCount >= minimumSoftCueWords &&
        !["لكن", "ولكن", "بل"].includes(nextArabic))
    ) {
      cuts.push(index + 1);
      chunkStart = index + 1;
    }
  });
  return cuts;
}

function protectedRangesForRuns(
  sourceRuns: CaptionTextRun[] | undefined,
  textLength: number,
  references: LiveReference[] = [],
): TextRange[] {
  const ranges: TextRange[] = [];
  let cursor = 0;
  for (const run of sourceRuns ?? []) {
    const start = cursor;
    const end = Math.min(textLength, cursor + run.text.length);
    cursor += run.text.length;
    if ((run.kind === "quran" || run.kind === "hadith") && end > start) {
      ranges.push({ start, end });
    }
  }
  for (const reference of references) {
    if (!(reference.accepted || reference.display_verified)) continue;
    if (reference.start_char == null || reference.end_char == null) continue;
    const start = Math.max(0, Math.min(textLength, reference.start_char));
    const end = Math.max(start, Math.min(textLength, reference.end_char));
    if (end > start) ranges.push({ start, end });
  }
  return ranges;
}

function cutIsOutsideProtectedRanges(
  tokens: WordSpan[],
  cut: number,
  protectedRanges: TextRange[],
): boolean {
  if (cut <= 0 || cut >= tokens.length) return false;
  const offset = tokens[cut].start;
  return !protectedRanges.some(
    (range) => offset > range.start && offset < range.end,
  );
}

function partitionText(
  text: string,
  requestedCount: number,
  idealFractions?: number[],
  preserveSemanticCuts = true,
  protectedRanges: TextRange[] = [],
): TextRange[] {
  const tokens = words(text);
  if (!tokens.length) {
    return Array.from(
      { length: Math.max(1, requestedCount) },
      () => ({ start: 0, end: 0 }),
    );
  }
  const count = Math.max(1, Math.min(requestedCount, tokens.length));
  if (count === 1) return [{ start: 0, end: text.length }];
  const naturalCuts = Array.from(
    new Set(
      naturalTokenCuts(tokens, text).filter((cut) =>
        cutIsOutsideProtectedRanges(tokens, cut, protectedRanges),
      ),
    ),
  );
  const semanticCuts = Array.from(
    new Set(
      semanticTokenCuts(tokens, text).filter((cut) =>
        cutIsOutsideProtectedRanges(tokens, cut, protectedRanges),
      ),
    ),
  );
  const desiredCuts = count - 1;
  let cuts =
    !idealFractions?.length && naturalCuts.length === desiredCuts
      ? [...naturalCuts]
      : semanticCuts.length === desiredCuts || preserveSemanticCuts
        ? [...semanticCuts]
        : [];
  if (cuts.length > desiredCuts) {
    if (idealFractions?.length === desiredCuts) {
      const available = [...cuts];
      const selected: number[] = [];
      idealFractions.forEach((fraction, targetIndex) => {
        const previous = selected[selected.length - 1] ?? 0;
        const remaining = desiredCuts - targetIndex - 1;
        const candidates = available.filter((candidate) => {
          if (candidate <= previous) return false;
          return available.filter((later) => later > candidate).length >= remaining;
        });
        const target = tokens.length * fraction;
        const best = candidates.sort(
          (left, right) => Math.abs(left - target) - Math.abs(right - target),
        )[0];
        if (best != null) selected.push(best);
      });
      cuts = selected;
    } else {
      const naturalParts = cuts.length + 1;
      cuts = Array.from({ length: desiredCuts }, (_, index) => {
        const part = index + 1;
        const boundaryIndex = Math.max(
          0,
          Math.min(
            cuts.length - 1,
            Math.round((part * naturalParts) / count) - 1,
          ),
        );
        return cuts[boundaryIndex];
      });
    }
  }
  while (cuts.length < desiredCuts) {
    const occupied = [0, ...cuts, tokens.length].sort((a, b) => a - b);
    const candidates = idealFractions?.length
      ? idealFractions
          .map((fraction) =>
            Math.max(1, Math.min(tokens.length - 1, Math.round(tokens.length * fraction))),
          )
          .filter(
            (candidate) =>
              !cuts.includes(candidate) &&
              cutIsOutsideProtectedRanges(tokens, candidate, protectedRanges),
          )
          .map((candidate) => ({
            candidate,
            room: Math.min(
              ...occupied.map((boundary) => Math.abs(boundary - candidate)),
            ),
          }))
      : Array.from({ length: tokens.length - 1 }, (_, index) => index + 1)
          .filter(
            (candidate) =>
              !cuts.includes(candidate) &&
              cutIsOutsideProtectedRanges(tokens, candidate, protectedRanges),
          )
          .map((candidate) => ({
            candidate,
            room: Math.min(
              ...occupied.map((boundary) => Math.abs(boundary - candidate)),
            ),
          }));
    const next = candidates
      .filter(({ candidate }) => candidate > 0 && candidate < tokens.length)
      .sort((left, right) => right.room - left.room)[0]?.candidate;
    if (next == null || cuts.includes(next)) {
      const fallback = Array.from(
        { length: tokens.length - 1 },
        (_, index) => index + 1,
      ).find(
        (candidate) =>
          !cuts.includes(candidate) &&
          cutIsOutsideProtectedRanges(tokens, candidate, protectedRanges),
      );
      if (fallback == null) break;
      cuts.push(fallback);
    } else {
      cuts.push(next);
    }
    cuts.sort((left, right) => left - right);
  }
  const tokenCuts = [0, ...cuts, tokens.length];
  return tokenCuts.slice(0, -1).map((tokenStart, index) => ({
    start: index === 0 ? 0 : tokens[tokenStart].start,
    end:
      index === tokenCuts.length - 2
        ? text.length
        : tokens[tokenCuts[index + 1]].start,
  }));
}

function alignmentFractions(
  text: string,
  count: number,
  protectedRanges: TextRange[] = [],
): number[] {
  const tokens = words(text);
  if (count <= 1 || tokens.length <= 1) return [];
  const ranges = partitionText(text, count, undefined, true, protectedRanges);
  return ranges.slice(0, -1).map((range) => {
    const consumed = tokens.filter((token) => token.end <= range.end).length;
    return consumed / tokens.length;
  });
}

function runsForRange(
  sourceRuns: CaptionTextRun[] | undefined,
  fallback: string,
  range: TextRange,
): CaptionTextRun[] {
  const runs = sourceRuns?.length
    ? sourceRuns
    : [{ kind: "speech" as const, text: fallback }];
  const output: CaptionTextRun[] = [];
  let cursor = 0;
  for (const run of runs) {
    const runStart = cursor;
    const runEnd = cursor + run.text.length;
    cursor = runEnd;
    const start = Math.max(range.start, runStart);
    const end = Math.min(range.end, runEnd);
    if (end <= start) continue;
    output.push({
      ...run,
      text: run.text.slice(start - runStart, end - runStart),
    });
  }
  return output.length
    ? output
    : [{ kind: "speech", text: fallback.slice(range.start, range.end) }];
}

function readingDurationMs(texts: string[]): number {
  const requiredSeconds = texts.reduce((longest, text) => {
    const clean = text.trim();
    if (!clean) return longest;
    const byWords = words(clean).length / (195 / 60);
    const byCharacters = clean.length / 18;
    return Math.max(longest, byWords, byCharacters);
  }, 0);
  return Math.round(Math.min(10, Math.max(2.2, requiredSeconds + 0.5)) * 1000);
}

function mergeMisalignedSacredCues(
  cues: AudienceCue[],
  targetLocales: TargetLocale[],
): AudienceCue[] {
  const referenceLocations = new Map<string, Set<number>>();
  cues.forEach((cue, index) => {
    const runs = [
      ...cue.arabicRuns,
      ...targetLocales.flatMap(
        (locale) => cue.translationRuns[locale] ?? [],
      ),
    ];
    for (const run of runs) {
      if (
        (run.kind !== "quran" && run.kind !== "hadith") ||
        !run.reference_id
      ) {
        continue;
      }
      const locations = referenceLocations.get(run.reference_id) ?? new Set();
      locations.add(index);
      referenceLocations.set(run.reference_id, locations);
    }
  });

  const intervals = Array.from(referenceLocations.values())
    .filter((locations) => locations.size > 1)
    .map((locations) => {
      const indexes = Array.from(locations).sort((left, right) => left - right);
      // Keep one neighbouring cue on either side of a cross-locale sacred
      // anchor. Attribution and continuation text commonly move across the
      // verse boundary during translation; this small context envelope keeps
      // the Arabic and translation semantically paired without retranslation.
      return {
        start: Math.max(0, indexes[0] - 1),
        end: Math.min(cues.length - 1, indexes[indexes.length - 1] + 1),
      };
    })
    .sort((left, right) => left.start - right.start)
    .reduce<TextRange[]>((merged, interval) => {
      const previous = merged[merged.length - 1];
      if (previous && interval.start <= previous.end) {
        previous.end = Math.max(previous.end, interval.end);
      } else {
        merged.push({ ...interval });
      }
      return merged;
    }, []);

  if (!intervals.length) return cues;

  const output: AudienceCue[] = [];
  let cueIndex = 0;
  let intervalIndex = 0;
  while (cueIndex < cues.length) {
    const interval = intervals[intervalIndex];
    if (!interval || interval.start !== cueIndex) {
      output.push(cues[cueIndex]);
      cueIndex += 1;
      continue;
    }

    const parts = cues.slice(interval.start, interval.end + 1);
    const translations: Partial<Record<TargetLocale, string>> = {};
    const translationRuns: Partial<Record<TargetLocale, CaptionTextRun[]>> = {};
    for (const locale of targetLocales) {
      translations[locale] = parts
        .map((part) => part.translations[locale] ?? "")
        .join("");
      translationRuns[locale] = parts.flatMap(
        (part) => part.translationRuns[locale] ?? [],
      );
    }
    const references = Array.from(
      new Map(
        parts.flatMap((part) => part.references).map((reference) => [
          reference.id,
          reference,
        ]),
      ).values(),
    );
    const arabicText = parts.map((part) => part.arabicText).join("");
    output.push({
      ...parts[0],
      id: `${parts[0].segmentId}:${parts[0].index}-${parts[parts.length - 1].index}`,
      arabicText,
      arabicRuns: parts.flatMap((part) => part.arabicRuns),
      translations,
      translationRuns,
      references,
      durationMs: readingDurationMs([
        arabicText,
        ...targetLocales.map((locale) => translations[locale] ?? ""),
      ]),
    });
    cueIndex = interval.end + 1;
    intervalIndex += 1;
  }

  return output.map((cue, index) => ({
    ...cue,
    index,
    count: output.length,
  }));
}

export function buildAudienceCues(
  segment: LiveSegment,
  targetLocales: TargetLocale[],
): AudienceCue[] {
  const localeTexts = targetLocales.map(
    (locale) =>
      segment.translations?.[locale] ??
      (locale === "en" ? segment.translation ?? "" : ""),
  );
  const texts = [segment.arabic_text, ...localeTexts].filter(Boolean);
  const smallestWordCount = Math.max(
    1,
    Math.min(...texts.map((text) => Math.max(1, words(text).length))),
  );
  const alignmentLocaleIndex = localeTexts.findIndex(Boolean);
  const alignmentSource =
    alignmentLocaleIndex >= 0
      ? localeTexts[alignmentLocaleIndex]
      : segment.arabic_text;
  const requestedCueCount = Math.min(
    smallestWordCount,
    naturalCueCount(alignmentSource),
  );
  const arabicProtectedRanges = protectedRangesForRuns(
    segment.text_runs,
    segment.arabic_text.length,
    segment.references,
  );
  const localeProtectedRanges = Object.fromEntries(
    targetLocales.map((locale, localeIndex) => [
      locale,
      protectedRangesForRuns(
        segment.translation_runs?.[locale],
        (localeTexts[localeIndex] ?? "").length,
      ),
    ]),
  ) as Record<TargetLocale, TextRange[]>;
  // Translations usually contain more reliable sentence punctuation than raw
  // ASR Arabic. Keep the session's primary target as the alignment guide so an
  // extra comma in another locale cannot reorder the bilingual pairing.
  const alignmentProtectedRanges =
    alignmentLocaleIndex >= 0
      ? localeProtectedRanges[targetLocales[alignmentLocaleIndex]]
      : arabicProtectedRanges;

  // A sacred run is one presentation atom. If any enabled language cannot be
  // divided into the requested number of cues without cutting such a run,
  // reduce the shared cue count for every language and recalculate together.
  let cueCount = requestedCueCount;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const fractions = alignmentFractions(
      alignmentSource,
      cueCount,
      alignmentProtectedRanges,
    );
    const rangeCounts = [
      partitionText(
        segment.arabic_text,
        cueCount,
        fractions,
        true,
        arabicProtectedRanges,
      ).length,
      ...targetLocales
        .map((locale, localeIndex) => ({
          locale,
          text: localeTexts[localeIndex] ?? "",
        }))
        .filter(({ text }) => Boolean(text))
        .map(({ locale, text }) =>
          partitionText(
            text,
            cueCount,
            fractions,
            true,
            localeProtectedRanges[locale],
          ).length,
        ),
    ];
    const safeCount = Math.max(1, Math.min(cueCount, ...rangeCounts));
    if (safeCount === cueCount) break;
    cueCount = safeCount;
  }

  const sharedFractions = alignmentFractions(
    alignmentSource,
    cueCount,
    alignmentProtectedRanges,
  );
  const arabicRanges = partitionText(
    segment.arabic_text,
    cueCount,
    sharedFractions,
    true,
    arabicProtectedRanges,
  );
  const localeRanges = Object.fromEntries(
    targetLocales.map((locale, localeIndex) => [
      locale,
      partitionText(
        localeTexts[localeIndex] ?? "",
        cueCount,
        sharedFractions,
        true,
        localeProtectedRanges[locale],
      ),
    ]),
  ) as Record<TargetLocale, TextRange[]>;

  const cues = Array.from({ length: cueCount }, (_, index) => {
    const arabicRange = arabicRanges[index];
    const arabicRuns = runsForRange(
      segment.text_runs,
      segment.arabic_text,
      arabicRange,
    );
    const translations: Partial<Record<TargetLocale, string>> = {};
    const translationRuns: Partial<Record<TargetLocale, CaptionTextRun[]>> = {};
    for (let localeIndex = 0; localeIndex < targetLocales.length; localeIndex += 1) {
      const locale = targetLocales[localeIndex];
      const text = localeTexts[localeIndex] ?? "";
      const range = localeRanges[locale][index];
      translations[locale] = text.slice(range.start, range.end);
      translationRuns[locale] = runsForRange(
        segment.translation_runs?.[locale],
        text,
        range,
      );
    }
    const referenceIds = new Set(
      [...arabicRuns, ...Object.values(translationRuns).flat()]
        .map((run) => run.reference_id)
        .filter(Boolean),
    );
    const references = segment.references.filter(
      (reference) =>
        referenceIds.has(reference.id) ||
        ((reference.accepted || reference.display_verified) &&
          reference.start_char != null &&
          reference.end_char != null &&
          reference.start_char < arabicRange.end &&
          reference.end_char > arabicRange.start),
    );
    return {
      id: `${segment.id}:${index}`,
      segmentId: segment.id,
      index,
      count: cueCount,
      arabicText: segment.arabic_text.slice(arabicRange.start, arabicRange.end),
      arabicRuns,
      translations,
      translationRuns,
      references,
      durationMs: readingDurationMs([
        segment.arabic_text.slice(arabicRange.start, arabicRange.end),
        ...targetLocales.map((locale) => translations[locale] ?? ""),
      ]),
    };
  });
  return mergeMisalignedSacredCues(cues, targetLocales);
}
