import type { LiveDraft, LiveSegment } from "./types";

export interface LiveUtteranceText {
  id: string;
  stable: string;
  unstable: string;
  full: string;
  order: number;
}

export interface LiveTranscriptState {
  draftRevision: number;
  tokenCursor: number;
  pendingSegmentId: string | null;
  pendingText: string;
  edgeTailPending: boolean;
  utterances: LiveUtteranceText[];
  nextOrder: number;
}

export type LiveTranscriptAction =
  | {
      type: "partial";
      utteranceId: string;
      text: string;
      stableText: string;
    }
  | {
      type: "final";
      utteranceId: string | null;
      segment: LiveSegment;
      semanticPending: boolean;
      displayStableText?: string;
      edgeTailPending?: boolean;
    }
  | { type: "semanticReady"; segmentId: string | null }
  | {
      type: "syncDraft";
      draft: LiveDraft | null;
      revision: number;
      tokenCursor: number;
    }
  | { type: "reset" };

export const emptyLiveTranscript: LiveTranscriptState = {
  draftRevision: 0,
  tokenCursor: 0,
  pendingSegmentId: null,
  pendingText: "",
  edgeTailPending: false,
  utterances: [],
  nextOrder: 0,
};

function clean(text: string): string {
  return text.trim().replace(/\s+/g, " ");
}

function normalizedArabicWord(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]/g, "")
    .replace(/[أإآٱ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/ؤ/g, "و")
    .replace(/ئ/g, "ي")
    .replace(/ة/g, "ه")
    .replace(/ـ/g, "");
}

function joinStableHandoff(left: string, right: string): string {
  const leftWords = clean(left).split(" ").filter(Boolean);
  let rightWords = clean(right).split(" ").filter(Boolean);
  if (!leftWords.length) return rightWords.join(" ");
  if (!rightWords.length) return leftWords.join(" ");

  const maximum = Math.min(8, leftWords.length, rightWords.length);
  for (let size = maximum; size >= 1; size -= 1) {
    const leftTail = leftWords.slice(-size).map(normalizedArabicWord);
    const rightHead = rightWords.slice(0, size).map(normalizedArabicWord);
    const anchored = leftTail.slice(0, -1).every((word, index) => word === rightHead[index]);
    const fragment = leftTail.at(-1) ?? "";
    const completed = rightHead.at(-1) ?? "";
    const extension = completed.length - fragment.length;
    const knownShort = ["الل", "محم", "الارحا", "والارحا"].includes(fragment);
    if (
      anchored &&
      completed.startsWith(fragment) &&
      extension > 0 &&
      ((fragment.length >= 3 && extension >= 2) || size >= 2 || knownShort || fragment.length === 1)
    ) {
      leftWords[leftWords.length - 1] = rightWords[size - 1];
      rightWords = rightWords.slice(size);
      return [...leftWords, ...rightWords].join(" ");
    }
  }

  for (let size = maximum; size >= 2; size -= 1) {
    const leftTail = leftWords.slice(-size).map(normalizedArabicWord);
    const rightHead = rightWords.slice(0, size).map(normalizedArabicWord);
    if (leftTail.every((word, index) => word && word === rightHead[index])) {
      return [...leftWords, ...rightWords.slice(size)].join(" ");
    }
  }
  return [...leftWords, ...rightWords].join(" ");
}

/** Stable text from all acoustic managers as one visually reconciled stream. */
export function reconciledLiveStableText(state: LiveTranscriptState): string {
  return state.utterances.reduce(
    (combined, utterance) => joinStableHandoff(combined, utterance.stable),
    clean(state.pendingText),
  );
}

function commonWordPrefix(left: string, right: string): string {
  const a = clean(left).split(" ").filter(Boolean);
  const b = clean(right).split(" ").filter(Boolean);
  let count = 0;
  while (count < a.length && count < b.length && a[count] === b[count]) count += 1;
  return a.slice(0, count).join(" ");
}

function preferConfirmedStable(supplied: string, inferred: string): string {
  const suppliedWords = clean(supplied).split(" ").filter(Boolean);
  const inferredWords = clean(inferred).split(" ").filter(Boolean);
  if (!suppliedWords.length) return inferredWords.join(" ");
  if (inferredWords.length <= suppliedWords.length) return suppliedWords.join(" ");
  const preservesSupplied = suppliedWords.every(
    (word, index) =>
      normalizedArabicWord(word) === normalizedArabicWord(inferredWords[index] ?? ""),
  );
  return preservesSupplied ? inferredWords.join(" ") : suppliedWords.join(" ");
}

function monotonicStable(previous: string, candidate: string): string {
  const oldValue = clean(previous);
  const newValue = clean(candidate);
  if (!oldValue) return newValue;
  if (!newValue || oldValue.startsWith(newValue)) return oldValue;
  if (newValue.startsWith(oldValue)) return newValue;
  return oldValue;
}

function continuation(full: string, stable: string): string {
  const normalizedFull = clean(full);
  const normalizedStable = clean(stable);
  if (!normalizedStable) return normalizedFull;
  if (normalizedFull === normalizedStable) return "";
  if (normalizedFull.startsWith(`${normalizedStable} `)) {
    return normalizedFull.slice(normalizedStable.length).trim();
  }
  const stableWords = normalizedStable.split(" ").length;
  const fullWords = normalizedFull.split(" ");
  return fullWords.slice(stableWords).join(" ");
}

export function liveTranscriptReducer(
  state: LiveTranscriptState,
  action: LiveTranscriptAction,
): LiveTranscriptState {
  if (action.type === "reset") return emptyLiveTranscript;
  if (action.type === "syncDraft") {
    if (action.revision < state.draftRevision) return state;
    return {
      ...state,
      draftRevision: action.revision,
      tokenCursor: action.tokenCursor,
      pendingSegmentId: action.draft?.id ?? null,
      pendingText: clean(action.draft?.text ?? ""),
      edgeTailPending: false,
      utterances: [],
    };
  }
  if (action.type === "semanticReady") {
    if (!action.segmentId || action.segmentId !== state.pendingSegmentId) return state;
    // A semantic unit has one visual owner. Once it becomes a caption tab it
    // must leave the live buffer in the same render; any newer utterance stays
    // here and continues independently.
    return {
      ...state,
      pendingSegmentId: null,
      pendingText: "",
      edgeTailPending: false,
    };
  }
  if (action.type === "final") {
    const utterances = action.utteranceId
      ? state.utterances.filter((item) => item.id !== action.utteranceId)
      : state.utterances;
    return {
      ...state,
      utterances,
      pendingSegmentId: action.semanticPending ? action.segment.id : null,
      pendingText: action.semanticPending
        ? clean(action.displayStableText ?? action.segment.arabic_text)
        : "",
      edgeTailPending: Boolean(action.semanticPending && action.edgeTailPending),
    };
  }

  const text = clean(action.text);
  if (!text) return state;
  const index = state.utterances.findIndex((item) => item.id === action.utteranceId);
  const previous = index >= 0 ? state.utterances[index] : undefined;
  const inferredStable = previous ? commonWordPrefix(previous.full, text) : "";
  const stable = monotonicStable(
    previous?.stable ?? "",
    preferConfirmedStable(action.stableText, inferredStable),
  );
  const incoming: LiveUtteranceText = {
    id: action.utteranceId,
    stable,
    unstable: continuation(text, stable),
    full: text,
    order: previous?.order ?? state.nextOrder,
  };
  const utterances = [...state.utterances];
  if (index >= 0) utterances[index] = incoming;
  else utterances.push(incoming);
  utterances.sort((left, right) => left.order - right.order);
  return {
    ...state,
    edgeTailPending: false,
    utterances,
    nextOrder: previous ? state.nextOrder : state.nextOrder + 1,
  };
}
