export type LiveMode = "local_only" | "cloud_allowed";
export type AsrEngine =
  | "adaptive"
  | "nemotron"
  | "whisperkit"
  | "cohere_arabic"
  | "speechmatics";
export type TranslationEngine =
  | "local"
  | "auto"
  | "deepl"
  | "microsoft"
  | "google"
  | "libretranslate"
  | "smartcat";
export type InputProfile = "line" | "microphone";
export type CaptureSource = "device" | "video_url";

export interface MediaSourceInfo {
  id: string;
  title: string;
  duration_seconds: number | null;
  uploader: string | null;
  webpage_url: string;
  extractor: string | null;
  content_url: string;
  /** Split-track sources: content_url is video-only and this audio drives capture. */
  audio_url?: string | null;
  has_video?: boolean;
}
export type ReviewPolicy = "fast_safe_auto" | "review_all";
export type TargetLocale = "en" | "de";

export interface LiveSession {
  id: string;
  title: string;
  speaker: string;
  mode: LiveMode;
  asr_engine: AsrEngine;
  translation_engine: TranslationEngine;
  source_locale: string;
  target_locale: TargetLocale;
  target_locales: TargetLocale[];
  input_profile: InputProfile;
  review_policy: ReviewPolicy;
  auto_publish_delay_seconds: number;
  caption_delivery?: "early" | "verified";
  output_paused?: boolean;
  audio_sample_cursor: number;
  phrase_hints: string[];
  spoken_locales?: TargetLocale[];
  speech_voice_id?: string | null;
  status: "preflight" | "live" | "ending" | "ended";
  selected_asr: string;
  selected_translation: string;
  created_at: string;
  started_at: string | null;
  ended_at: string | null;
  audience_token?: string | null;
}

export interface LiveReference {
  id: string;
  kind: "quran" | "hadith";
  reference: string;
  title: string;
  confidence: number;
  status: string;
  source_name: string;
  source_url?: string | null;
  verification_url?: string | null;
  detected_text?: string | null;
  canonical_arabic_text?: string | null;
  canonical_replacement_text?: string | null;
  canonical_english_text?: string | null;
  canonical_translations: Partial<Record<TargetLocale, string>>;
  canonical_translation_replacements: Partial<Record<TargetLocale, string>>;
  canonical_translation_sources: Partial<Record<TargetLocale, string>>;
  start_char?: number | null;
  end_char?: number | null;
  exact: boolean;
  accepted: boolean;
  display_verified: boolean;
  decision: "auto_verified" | "ambiguous" | "rejected";
  alternate_references: string[];
  corpus_version?: string | null;
  source_attribution?: string | null;
  translation_excerpt_confidence?: number | null;
}

export interface CaptionTextRun {
  kind: "speech" | "quran" | "hadith";
  text: string;
  reference_id?: string | null;
}

export interface CaptionOutput {
  session_id: string;
  segment_id: string;
  semantic_sequence: number;
  locale: TargetLocale;
  revision: number;
  source_version: string;
  status: "provisional" | "verified" | "reviewed" | "unverified";
  arabic_text: string;
  text: string;
  text_runs: CaptionTextRun[];
  translation_runs: CaptionTextRun[];
  references: LiveReference[];
  start_seconds: number;
  end_seconds: number;
  published_at: string;
}

export interface MediaClockAnchor {
  id?: string;
  session_seconds: number;
  media_seconds: number;
  source_id: string;
  epoch: string;
  kind: "manual" | "video";
}

export interface AsrCandidate {
  provider: string;
  text: string;
  latency_ms?: number | null;
  selected: boolean;
}

export interface StableAsrToken {
  text: string;
  start_seconds: number;
  end_seconds: number;
  stable: boolean;
  posterior?: number | null;
}

export interface LiveDraft {
  id: string;
  session_id: string;
  revision: number;
  token_cursor: number;
  finalized_text: string;
  active_utterances: Record<string, string>;
  active_revisions: Record<string, number>;
  stable_tokens: StableAsrToken[];
  asr_provider: string;
  asr_candidates: AsrCandidate[];
  asr_uncertainty_reasons: string[];
  confidence?: number | null;
  start_seconds: number;
  end_seconds: number;
  asr_latency_ms?: number | null;
  stage_timings_ms: Record<string, number>;
  created_at: string;
  updated_at: string;
  text: string;
}

export interface LiveSegment {
  id: string;
  session_id: string;
  revision: number;
  semantic_sequence?: number | null;
  processing_generation: number;
  ready_generation?: number | null;
  stage:
    | "assembling"
    | "final"
    | "translating"
    | "auto_pending"
    | "queued"
    | "review_required"
    | "published"
    | "failed";
  bundle_status:
    | "preparing"
    | "review_window"
    | "held"
    | "published"
    | "failed";
  arabic_text: string;
  translation?: string | null;
  translations: Partial<Record<TargetLocale, string>>;
  asr_provider: string;
  translation_provider?: string | null;
  translation_providers: Partial<Record<TargetLocale, string>>;
  translation_errors: Partial<Record<TargetLocale, string>>;
  translation_drafts: Partial<Record<TargetLocale, string>>;
  translation_warnings: Partial<
    Record<TargetLocale, TranslationWarning[]>
  >;
  asr_candidates: AsrCandidate[];
  asr_uncertainty_reasons: string[];
  verification_status:
    | "pending"
    | "confirmed"
    | "replaced"
    | "timed_out"
    | "review_required";
  verification_provider?: string | null;
  source_status: "provisional" | "ready";
  source_ready_at?: string | null;
  boundary_reason?: string | null;
  boundary_confidence?: number | null;
  boundary_kind?: "natural" | "soft" | "emergency" | null;
  confidence?: number | null;
  start_seconds: number;
  end_seconds: number;
  references: LiveReference[];
  review_reasons: string[];
  published: boolean;
  auto_publish_at?: string | null;
  review_deadline_at?: string | null;
  text_runs: CaptionTextRun[];
  translation_runs: Partial<Record<TargetLocale, CaptionTextRun[]>>;
  stage_timings_ms: Record<string, number>;
  endpoint_latency_ms?: number | null;
  asr_latency_ms?: number | null;
  translation_latency_ms?: number | null;
  translation_latencies_ms: Partial<Record<TargetLocale, number>>;
  created_at: string;
  updated_at: string;
}

export interface TranslationWarning {
  code:
    | "missing_name"
    | "missing_number"
    | "missing_role"
    | "missing_negation";
  message: string;
  source_text?: string | null;
  start_char?: number | null;
  end_char?: number | null;
}

export interface SegmentRevision {
  segment_id: string;
  revision: number;
  arabic_text: string;
  translations: Partial<Record<TargetLocale, string>>;
  occurred_at: string;
}

export type SuggestionField =
  | "arabic"
  | "translation"
  | "translation_en"
  | "translation_de";

export interface TextSuggestion {
  replacement: string;
  source:
    | "venue_hint"
    | "terminology"
    | "reference_candidate"
    | "asr_candidate"
    | "quran_vocabulary"
    | "local_context";
  reason: string;
}

export interface SegmentSuggestionResponse {
  segment_id: string;
  revision: number;
  field: SuggestionField;
  selected_text: string;
  start_char: number;
  end_char: number;
  suggestions: TextSuggestion[];
}

export interface ReferenceSearchResponse {
  segment: LiveSegment;
  matches: LiveReference[];
}

export interface LiveEvent {
  type: string;
  session_id: string;
  seq: number;
  segment_id?: string | null;
  revision?: number | null;
  occurred_at: string;
  payload: {
    text?: string;
    stable_text?: string;
    display_stable_text?: string;
    edge_tail_pending?: boolean;
    utterance_id?: string | null;
    semantic_pending?: boolean;
    provider?: string;
    reason?: string;
    component?: string;
    segment?: LiveSegment;
    session?: LiveSession;
    segments?: LiveSegment[];
    outputs?: CaptionOutput[];
    output?: CaptionOutput;
    live_draft?: LiveDraft | null;
    draft_revision?: number;
    token_cursor?: number;
    reset_seq?: number;
    [key: string]: unknown;
  };
}

export interface VoiceProfile {
  id: string;
  created_at: string;
  duration_seconds: number;
  consent: {
    speaker_name: string;
    recorded_by: string;
    recorded_on: string;
    consent_text: string;
    consent_accepted: boolean;
    intended_use: string;
  };
}

export interface SpeechLocaleStatus {
  backlog_seconds: number;
  tempo: number;
  lagging: boolean;
  paused: boolean;
  queued_cues: number;
  spoken_cues: number;
  median_first_audio_ms: number | null;
  listeners: number;
  dropped_chunks: number;
}

export interface VoiceCaptureStatus {
  state: "idle" | "collecting" | "saving" | "ready" | "failed" | "cancelled";
  collected_seconds: number;
  target_seconds: number;
  voice_id?: string | null;
  speaker_name?: string;
  message?: string | null;
}

export interface SpeechStatus {
  spoken_locales: TargetLocale[];
  tts: { available: boolean; configured: boolean; model?: string | null; max_languages?: number };
  capture?: VoiceCaptureStatus;
  active: boolean;
  voice: "cloned" | "neutral" | null;
  locales: Partial<Record<TargetLocale, SpeechLocaleStatus>>;
}

export interface Readiness {
  ready: boolean;
  tts?: {
    available: boolean;
    configured: boolean;
    server_available?: boolean;
    model?: string | null;
    max_languages?: number;
  };
  local_asr: {
    available: boolean;
    configured?: boolean;
    provider: string;
    model: string;
    reason?: string | null;
  };
  nemotron_asr: {
    available: boolean;
    provider: string;
    model: string;
    streaming_pcm?: boolean;
    fallback?: boolean;
  };
  cohere_asr: {
    available: boolean;
    server_available: boolean;
    configured?: boolean;
    provider: string;
    model: string;
    device_check: {
      valid: boolean;
      realtime_factor?: number;
      live_stack_memory_gb?: number;
      elapsed_seconds?: number;
      sample_seconds?: number;
    };
  };
  asr_engines: Record<string, {
    available: boolean;
    configured?: boolean;
    provider: string;
    model: string;
    reason?: string | null;
  }>;
  local_translation: {
    available: boolean;
    model: string;
    license_accepted: boolean;
  };
  translation_engines: Record<string, {
    available: boolean;
    configured?: boolean;
    provider: string;
    model: string;
    reason?: string | null;
  }>;
  references: {
    local_database?: {
      quran_ayahs: number;
      quran_translations: number;
      hadiths: number;
    };
  };
  relay: {
    configured: boolean;
    mode: string;
    lan_url?: string | null;
    tls_ready?: boolean;
    secure_lan_url?: string | null;
    ca_profile_url?: string | null;
    ca_certificate_url?: string | null;
  };
  warnings: string[];
}
