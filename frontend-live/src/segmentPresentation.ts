import type {
  CaptionTextRun,
  LiveEvent,
  LiveReference,
  LiveSegment,
} from "./types";

export interface SegmentSourcePresentation {
  arabicText: string;
  textRuns: CaptionTextRun[];
  references: LiveReference[];
  revision: number;
  status: "provisional" | "ready";
}

export type SegmentSourcePresentations = Record<
  string,
  SegmentSourcePresentation
>;

export function sourcePresentationFromSegment(
  segment: LiveSegment,
): SegmentSourcePresentation {
  return {
    arabicText: segment.arabic_text,
    textRuns: segment.text_runs,
    references: segment.references,
    revision: segment.revision,
    status: segment.source_status ?? "ready",
  };
}

export function hydrateSourcePresentations(
  segments: LiveSegment[],
): SegmentSourcePresentations {
  return Object.fromEntries(
    segments.map((segment) => [
      segment.id,
      sourcePresentationFromSegment(segment),
    ]),
  );
}

export function applySourcePresentationEvent(
  current: SegmentSourcePresentations,
  event: LiveEvent,
): SegmentSourcePresentations {
  const segment = event.payload.segment;
  if (!segment) return current;
  const existing = current[segment.id];
  const origin = String(event.payload.origin ?? "");

  // REST mutation responses and WebSocket events can cross in flight. Never
  // let an older pipeline event roll a presentation snapshot back after a
  // reviewer edit (or a newer source-ready commit) has already been applied.
  if (existing && segment.revision < existing.revision) return current;

  if (event.type === "semantic.unit_ready" || event.type === "semantic.ready") {
    if (existing) return current;
    return {
      ...current,
      [segment.id]: sourcePresentationFromSegment(segment),
    };
  }

  if (
    event.type === "segment.source_ready" ||
    (event.type === "segment.revised" && origin === "moderator")
  ) {
    return {
      ...current,
      [segment.id]: sourcePresentationFromSegment(segment),
    };
  }

  if (
    existing &&
    segment.source_status === "ready" &&
    (event.type === "reference.resolved" ||
      event.type === "reference.candidates")
  ) {
    // Late reference discovery is metadata-only: retain the committed Arabic
    // and change only its typed styling/citation information.
    return {
      ...current,
      [segment.id]: {
        ...existing,
        textRuns: segment.text_runs,
        references: segment.references,
        revision: segment.revision,
        status: "ready",
      },
    };
  }

  // Compatibility for an older edge runtime that has no source-ready event.
  if (
    event.type === "translation.started" &&
    segment.source_status === "ready" &&
    existing?.status !== "ready"
  ) {
    return {
      ...current,
      [segment.id]: sourcePresentationFromSegment(segment),
    };
  }

  return current;
}

export function presentedSegment(
  segment: LiveSegment,
  presentation: SegmentSourcePresentation | undefined,
): LiveSegment {
  if (!presentation) return segment;
  return {
    ...segment,
    arabic_text: presentation.arabicText,
    text_runs: presentation.textRuns,
    references: presentation.references,
    source_status: presentation.status,
  };
}
