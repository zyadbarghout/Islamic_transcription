import type { CaptionOutput, TargetLocale } from "./types";
import type { AudienceCue } from "./audienceCues";

export function upsertOutput(current: CaptionOutput[], incoming: CaptionOutput): CaptionOutput[] {
  const index = current.findIndex((item) => item.segment_id === incoming.segment_id && item.locale === incoming.locale);
  if (index < 0) return [...current, incoming];
  if (current[index].revision >= incoming.revision) return current;
  const next = [...current];
  next[index] = incoming;
  return next;
}

export function outputCues(outputs: CaptionOutput[], locale: TargetLocale): AudienceCue[] {
  return outputs.filter((output) => output.locale === locale)
    .sort((a, b) => a.semantic_sequence - b.semantic_sequence || a.start_seconds - b.start_seconds)
    .map((output) => ({
      id: `${output.segment_id}:0`, segmentId: output.segment_id, index: 0, count: 1,
      arabicText: output.arabic_text, arabicRuns: output.text_runs,
      translations: { [locale]: output.text }, translationRuns: { [locale]: output.translation_runs },
      references: output.references,
      // Keep the complete semantic pair unless a real clause alignment exists.
      durationMs: Math.max(2200, Math.min(18000, 600 + Math.max(output.text.split(/\s+/u).length / 170 * 60000, output.text.length / 15 * 1000))),
    }));
}
