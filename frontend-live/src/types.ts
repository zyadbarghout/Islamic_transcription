export type LiveMode = "local_only";
export type AsrEngine = "adaptive" | "nemotron" | "whisperkit" | "cohere_arabic";
export type InputProfile = "line" | "microphone";
export type ReviewPolicy = "fast_safe_auto" | "review_all";
export type TargetLocale = "en" | "de";

export interface LiveSession {
  id: string;
  title: string;
  speaker: string;
  mode: LiveMode;
  asr_engine: AsrEngine;
  source_locale: string;
  target_locale: TargetLocale;
  target_locales: TargetLocale[];
  input_profile: InputProfile;
  review_policy: ReviewPolicy;
  auto_publish_delay_seconds: number;
  phrase_hints: string[];
  status: "preflight" | "live" | "ended";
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

export interface AsrCandidate {
  provider: string;
  text: string;
  latency_ms?: number | null;
  selected: boolean;
}

export interface LiveSegment {
  id: string;
  session_id: string;
  revision: number;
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
    utterance_id?: string | null;
    semantic_pending?: boolean;
    provider?: string;
    reason?: string;
    component?: string;
    segment?: LiveSegment;
    [key: string]: unknown;
  };
}

export interface Readiness {
  ready: boolean;
  local_asr: {
    available: boolean;
    provider: string;
    model: string;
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
  local_translation: {
    available: boolean;
    model: string;
    license_accepted: boolean;
  };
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
