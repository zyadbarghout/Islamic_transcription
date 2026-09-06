import type { LiveSegment } from "./types";

export const LIVE_CAPTION_TAB_ID = "__live_caption__";

export function compareSpeechOrder(left: LiveSegment, right: LiveSegment): number {
  if (
    left.semantic_sequence != null &&
    right.semantic_sequence != null &&
    left.semantic_sequence !== right.semantic_sequence
  ) {
    return left.semantic_sequence - right.semantic_sequence;
  }
  const byStart = left.start_seconds - right.start_seconds;
  if (Math.abs(byStart) > 0.0001) return byStart;
  const byCreation =
    new Date(left.created_at).getTime() - new Date(right.created_at).getTime();
  if (byCreation !== 0) return byCreation;
  return left.id.localeCompare(right.id);
}

export function resolveReviewSelection(
  current: string | null,
  orderedPendingIds: string[],
  liveAvailable: boolean,
  livePinned: boolean,
): string | null {
  if (
    current === LIVE_CAPTION_TAB_ID &&
    liveAvailable &&
    livePinned
  ) {
    return current;
  }
  if (current && orderedPendingIds.includes(current)) return current;
  return orderedPendingIds[0] ??
    (liveAvailable ? LIVE_CAPTION_TAB_ID : null);
}
