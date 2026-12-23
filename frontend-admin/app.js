const api = "/api";
const LANGUAGES = {
  ar: ["Arabic", "ar-SA"],
  en: ["English", "en-US"],
  de: ["German", "de-DE"],
  fr: ["French", "fr-FR"],
  tr: ["Turkish", "tr-TR"],
  ur: ["Urdu", "ur-PK"],
  id: ["Indonesian", "id-ID"],
  ms: ["Malay", "ms-MY"],
};
const TRANSLATION_PROVIDERS = [
  ["auto", "Auto"],
  ["hunyuan", "Hunyuan-MT"],
  ["deepl", "DeepL"],
  ["microsoft", "Microsoft Translator"],
  ["google", "Google Translate"],
  ["libretranslate", "LibreTranslate"],
  ["smartcat", "Smartcat"],
  ["local", "Argos"],
  ["nllb", "Meta NLLB-200"],
  ["gemma", "Gemma"],
];
const PROVIDER_NAMES = Object.fromEntries([
  ...TRANSLATION_PROVIDERS,
  ["canonical_local", "Verified reference translation"],
]);
const PROVIDER_UNAVAILABLE_MESSAGES = {
  gemma: "Start local Ollama and install a Gemma model first",
  hunyuan: "Start the local Hunyuan translation server first",
  google: "Google Translate API key is not configured",
  deepl: "DeepL API Free key is not configured",
  microsoft: "Microsoft Translator credentials are not configured",
  libretranslate: "Start LibreTranslate with its Arabic model first",
  smartcat: "Configure the Smartcat account, API key, and translation profile first",
  nllb: "Install the local NLLB model dependencies first",
};
const ASR_NAMES = {
  auto: "Auto transcription",
  speechmatics: "Speechmatics Arabic",
  huggingface: "Hugging Face Whisper",
  cohere: "Cohere Arabic 2B",
  whisper: "Local Whisper",
  gemma: "Local Whisper with Gemma suggestion",
};
let lecture = null;
let segments = [];
let selected = null;
let activeReviewTab = "queue";
let decisionInFlight = null;
let flashTimer = null;
let socket = null;
let audioStream = null;
let mediaRecorder = null;
let audioContext = null;
let audioAnalyser = null;
let vadFrame = null;
let lastSpeechAt = 0;
let listeningStartedAt = 0;
let listening = false;
let captureHasSpeech = false;
let manualCutRequested = false;
let noiseFloor = 0.008;
let uploadQueue = Promise.resolve();
let activeCaptureStartedAt = 0;
let recentCutAt = 0;
const $ = (id) => document.getElementById(id);

function escapeHtml(value = "") {
  return String(value).replace(/[&<>'"]/g, character => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "'": "&#39;",
    '"': "&quot;",
  })[character]);
}

function upsertSegment(segment) {
  const index = segments.findIndex(item => item.id === segment.id);
  if (index >= 0) segments[index] = segment; else segments.push(segment);
}

function isModified(segment) {
  return Boolean(segment.admin_corrected_text) || segment.translations.some(translation => translation.edited || translation.retranslated);
}

function hasTrustedReferenceTranslations(reference) {
  const trustedSource = reference.kind === "quran"
    ? reference.source_name === "Tanzil"
      && lecture.languages.every(language => (reference.translation_sources?.[language] || "").startsWith("QuranEnc.com"))
    : reference.kind === "hadith" && reference.source_name === "LK Hadith Corpus (Bukhari gold)";
  return trustedSource
    && ["verified", "admin_approved", "auto_applied"].includes(reference.status)
    && lecture.languages.every(language => Boolean(reference.translations?.[language]));
}

function pendingSegments() {
  return segments.filter(segment => segment.status === "draft");
}

function toast(message) {
  $("toast").textContent = message;
  $("toast").classList.add("show");
  setTimeout(() => $("toast").classList.remove("show"), 1800);
}

async function request(path, options = {}) {
  const response = await fetch(api + path, {headers: {"Content-Type": "application/json"}, ...options});
  if (!response.ok) {
    const raw = await response.text();
    try {
      throw new Error(JSON.parse(raw).detail || raw);
    } catch (error) {
      if (error instanceof SyntaxError) throw new Error(raw || `Request failed (${response.status})`);
      throw error;
    }
  }
  return response.json();
}

function languageOptions(selectedCode) {
  return Object.entries(LANGUAGES).map(([code, [name]]) =>
    `<option value="${code}" ${code === selectedCode ? "selected" : ""}>${name}</option>`
  ).join("");
}

function providerName(provider) {
  return PROVIDER_NAMES[provider] || provider || "Unknown provider";
}

function providerOptions(selectedProvider) {
  return TRANSLATION_PROVIDERS.map(([value, label]) =>
    `<option value="${value}" ${value === selectedProvider ? "selected" : ""}>${label}</option>`
  ).join("");
}

async function ensureProviderAvailable(provider) {
  if (["auto", "local"].includes(provider)) return true;
  const health = await fetch("/health").then(response => response.json());
  if (health.translation[provider]) return true;
  toast(PROVIDER_UNAVAILABLE_MESSAGES[provider] || `${providerName(provider)} is unavailable`);
  return false;
}

function syncTranslationRouteStatus() {
  const element = $("translation-route-status");
  if (!element || !lecture) return;
  const latest = [...segments].reverse().find(segment => segment.translations.length);
  if (lecture.translation_provider === "auto") {
    const actual = latest
      ? [...new Set(latest.translations.map(item => providerName(item.provider)))].join(", ")
      : null;
    element.textContent = actual
      ? `Latest result used ${actual}`
      : lecture.privacy_mode
        ? "Auto will choose a local engine"
        : "The chosen engine will appear with each result";
    element.classList.toggle("resolved", Boolean(actual));
    return;
  }
  element.textContent = `Selected engine: ${providerName(lecture.translation_provider)}`;
  element.classList.add("resolved");
}

function initializeLanguageMenus() {
  $("source-language").innerHTML = languageOptions("ar");
  $("target-language").innerHTML = languageOptions("en");
  $("live-source-language").innerHTML = languageOptions("ar");
  $("live-target-language").innerHTML = languageOptions("en");
}

function connect() {
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/lectures/${lecture.id}`);
  socket.onopen = () => {$("connection").textContent = "Live";};
  socket.onclose = () => {$("connection").textContent = "Retrying"; setTimeout(connect, 1500);};
  socket.onmessage = ({data}) => {
    const event = JSON.parse(data);
    if (event.type === "lecture_updated") {
      lecture = event.payload;
      syncSessionControls();
      return;
    }
    const segment = event.payload;
    if (!segment.id) return;
    upsertSegment(segment);
    if (selected?.id === segment.id) selected = segment;
    if (decisionInFlight === segment.id) return;
    render();
  };
}

function render() {
  const drafts = pendingSegments();
  if (lecture?.moderator_enabled && activeReviewTab === "queue") {
    const selectedIsPending = selected && drafts.some(segment => segment.id === selected.id);
    if (!selectedIsPending) selected = drafts[0] || null;
  }
  $("segment-count").textContent = segments.length;
  $("published-count").textContent = segments.filter(s => s.status === "published").length;
  const completed = segments.filter(segment => segment.status !== "draft").length;
  const published = segments.filter(segment => segment.status === "published").length;
  const rejected = segments.filter(segment => segment.status === "rejected").length;
  const modified = segments.filter(isModified).length;
  $("review-badge").textContent = lecture?.moderator_enabled ? `${drafts.length} to review` : "Auto-publishing";
  $("review-complete-count").textContent = `${completed} completed`;
  $("review-progress").style.width = `${segments.length ? Math.round(completed / segments.length * 100) : 0}%`;
  $("review-title").textContent = selected?.status === "published"
    ? "Published segment"
    : selected?.status === "rejected"
      ? "Rejected segment"
      : selected
        ? "Current segment"
        : "Queue clear";
  const selectedPosition = selected ? drafts.findIndex(segment => segment.id === selected.id) + 1 : 0;
  $("review-position").textContent = selected?.status === "draft"
    ? `${selectedPosition} of ${drafts.length}`
    : selected
      ? "History"
      : "All reviewed";
  $("review-console").classList.toggle("queue-clear", !selected);
  $("queue-tab-count").textContent = drafts.length;
  $("published-tab-count").textContent = published;
  $("rejected-tab-count").textContent = rejected;
  $("modified-tab-count").textContent = modified;
  $("confidence").textContent = segments.length ? `${Math.round(segments.reduce((n,s)=>n+s.confidence,0)/segments.length*100)}%` : "—";
  syncTranslationRouteStatus();
  renderLedger();
  renderDetail();
}

function renderLedger() {
  const views = {
    queue: pendingSegments().filter(segment => segment.id !== selected?.id),
    published: segments.filter(segment => segment.status === "published"),
    rejected: segments.filter(segment => segment.status === "rejected"),
    modified: segments.filter(isModified),
  };
  const emptyMessages = {
    queue: ["No later segments", "The focused segment is the last item waiting for review."],
    published: ["Nothing published yet", "Approved segments will be recorded here."],
    rejected: ["Nothing rejected", "Rejected segments will be recorded here."],
    modified: ["No moderator edits", "Transcript and translation edits will be recorded here."],
  };
  document.querySelectorAll("[data-review-tab]").forEach(button => {
    const active = button.dataset.reviewTab === activeReviewTab;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
  const rows = views[activeReviewTab] || [];
  $("segments").innerHTML = rows.map(segment => {
    const references = segment.status === "published"
      ? segment.references.filter(reference => reference.status === "admin_approved" || reference.status === "auto_applied")
      : segment.references;
    const modified = isModified(segment);
    const selectable = true;
    return `<article class="segment ledger-row ${selectable ? "selectable" : ""} ${selected?.id === segment.id ? "selected" : ""}" ${selectable ? `data-id="${segment.id}"` : ""}>
      <div>
        <div class="segment-flags">
          ${references.map(reference => `<span class="reference-tag ${escapeHtml(reference.kind)}">${reference.kind === "quran" ? "QURAN" : "HADITH"} · ${escapeHtml(reference.reference)}</span>`).join("")}
          ${modified ? '<span class="modified-tag">MODIFIED</span>' : ""}
        </div>
        <p class="arabic" dir="auto">${escapeHtml(segment.arabic_text)}</p>
        <p class="segment-meta">${formatTimestamp(segment.start_seconds)} → ${formatTimestamp(segment.end_seconds)} · <span class="confidence">${Math.round(segment.confidence * 100)}% confidence</span></p>
      </div>
      <span class="status status-${escapeHtml(segment.status)}">${escapeHtml(segment.status)}</span>
    </article>`;
  }).join("") || `<div class="ledger-empty"><strong>${emptyMessages[activeReviewTab][0]}</strong><p>${emptyMessages[activeReviewTab][1]}</p></div>`;
  document.querySelectorAll(".ledger-row[data-id]").forEach(element => {
    element.onclick = () => {
      selected = segments.find(segment => segment.id === element.dataset.id) || selected;
      render();
      $("review-console").scrollIntoView({behavior: "smooth", block: "start"});
    };
  });
}

function formatTimestamp(seconds) {
  const value = Math.max(0, Math.round(seconds || 0));
  const minutes = Math.floor(value / 60);
  return `${String(minutes).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}

function formatPreciseTimestamp(seconds) {
  const value = Math.max(0, seconds || 0);
  const minutes = Math.floor(value / 60);
  return `${String(minutes).padStart(2, "0")}:${String(Math.floor(value % 60)).padStart(2, "0")}.${Math.floor(value * 10) % 10}`;
}

function renderDetail() {
  if (!selected) {
    $("detail").className = "review-detail empty";
    $("detail").innerHTML = lecture?.moderator_enabled
      ? "<strong>Review queue complete</strong><p>New transcript segments will appear here automatically.</p>"
      : "<strong>Automatic publishing is active</strong><p>Incoming segments are sent directly to the audience.</p>";
    return;
  }
  const canReview = lecture.moderator_enabled && selected.status === "draft";
  const refs = selected.references.map(r => {
    const accepted = r.suggestion_accepted || ["admin_approved", "auto_applied"].includes(r.status);
    const trustedTranslation = hasTrustedReferenceTranslations(r);
    const canonical = r.canonical_arabic_text || r.excerpt;
    const verifiedExcerpts = Object.entries(r.translation_excerpts || {});
    return `<div class="reference reference-${escapeHtml(r.kind)}">
      <span class="reference-type">${r.kind === "quran" ? "QURAN VERSE" : "HADITH"} · ${accepted ? "accepted" : "suggestion"}</span>
      <strong>${escapeHtml(r.title)} · ${escapeHtml(r.reference)}</strong>
      <div class="reference-comparison">
        <div><small>Detected transcript span</small><p dir="rtl">${escapeHtml(r.detected_text || r.excerpt)}</p></div>
        <div><small>Canonical source text</small><p class="canonical-reference" dir="rtl">${escapeHtml(canonical)}</p></div>
      </div>
      <small>${Math.round(r.confidence*100)}% match · ${escapeHtml(r.status)} · Source: ${escapeHtml(r.source_name || "local")}</small>
      <small class="reference-trust-note ${trustedTranslation ? "verified" : "unverified"}">${trustedTranslation ? `Verified translation · ${escapeHtml(Object.values(r.translation_sources || {}).join(", "))}` : "Citation can be reviewer-approved; verified translation unavailable"}</small>
      ${verifiedExcerpts.length ? `<small class="reference-trust-note verified">Aligned verified excerpt: ${verifiedExcerpts.map(([language, value]) => `${escapeHtml(language.toUpperCase())}: ${escapeHtml(value)}`).join(" · ")}</small>` : ""}
    </div>`;
  }).join("");
  const hasCitationSuggestions = selected.references.some(r => r.start_char !== null && r.end_char !== null);
  const actions = canReview
    ? `<div class="decision-actions"><button id="publish" class="publish-action"><span aria-hidden="true">✓</span> Approve & publish</button>${hasCitationSuggestions ? '<button id="publish-with-citations" class="cite-action"><span aria-hidden="true">✓</span> Approve with best citations & publish</button>' : ""}<button id="reject" class="reject"><span aria-hidden="true">×</span> Reject</button></div>`
    : `<span class="status status-${escapeHtml(selected.status)}">${escapeHtml(selected.status)}</span>`;
  $("detail").className = "review-detail";
  const transcriptEditor = canReview
    ? `<div class="transcript-editor">${selected.raw_text && selected.raw_text !== selected.arabic_text ? `<small class="source-note">Raw ASR: ${escapeHtml(selected.raw_text)}</small>` : ""}${selected.llm_corrected_text ? `<div class="suggestion-note"><small>Gemma suggestion: ${escapeHtml(selected.llm_corrected_text)}</small><button id="use-gemma-suggestion" type="button">Use suggestion</button></div>` : ""}<textarea id="transcript-edit" dir="auto" aria-label="Arabic transcript">${escapeHtml(selected.arabic_text)}</textarea><div class="transcript-actions"><button id="save-transcript">Save & retranslate</button><button id="mark-quran" type="button">Mark as Quran</button><button id="mark-hadith" type="button">Mark as Hadith</button></div><small>Select transcript words before marking an uncertain citation.</small></div>`
    : `<p class="arabic review-arabic" dir="auto">${escapeHtml(selected.arabic_text)}</p>`;
  const translations = selected.translations.map(translation => {
    const selectedProvider = TRANSLATION_PROVIDERS.some(([value]) => value === translation.provider)
      ? translation.provider
      : "auto";
    const canRetranslate = selected.status !== "rejected";
    return `<div class="translation review-translation">
    <div class="translation-label"><label>${escapeHtml(LANGUAGES[translation.language]?.[0] || translation.language)}</label><div class="translation-badges"><span class="provider-pill" title="Actual engine used for this translation">${escapeHtml(providerName(translation.provider))}</span>${translation.edited ? '<span class="modified-tag">EDITED</span>' : ""}${translation.retranslated ? '<span class="modified-tag">RETRANSLATED</span>' : ""}</div></div>
    <textarea data-language="${escapeHtml(translation.language)}" ${canReview ? "" : "readonly"}>${escapeHtml(translation.text)}</textarea>
    ${canReview ? `<button data-save="${escapeHtml(translation.language)}">Save translation edit</button>` : ""}
    ${canRetranslate ? `<div class="retranslate-row"><select data-retranslate-provider="${escapeHtml(translation.language)}" aria-label="Translation engine for ${escapeHtml(LANGUAGES[translation.language]?.[0] || translation.language)}">${providerOptions(selectedProvider)}</select><button data-retranslate="${escapeHtml(translation.language)}" type="button">Retranslate</button></div>` : ""}
  </div>`;
  }).join("") || '<p class="segment-meta">No translation is available for this segment.</p>';
  $("detail").innerHTML = `<div class="review-current-bar">
      <div><span class="current-marker">${canReview ? "NOW REVIEWING" : "VIEWING HISTORY"}</span><p class="segment-meta">${formatTimestamp(selected.start_seconds)} → ${formatTimestamp(selected.end_seconds)} · ${Math.round(selected.confidence * 100)}% confidence</p></div>
      ${actions}
    </div>
    <div class="review-grid">
      <section class="review-source-column"><div class="column-heading"><span>01</span><h4>Arabic transcript</h4></div>${transcriptEditor}<div class="reference-stack">${refs || '<p class="segment-meta">No Quran or Hadith reference detected</p>'}</div></section>
      <section class="review-translation-column"><div class="column-heading"><span>02</span><h4>Audience translation</h4></div>${translations}</section>
    </div>`;
  if ($("use-gemma-suggestion")) $("use-gemma-suggestion").onclick = () => {$("transcript-edit").value = selected.llm_corrected_text;};
  $("detail").querySelectorAll("[data-save]").forEach(button => button.onclick = async () => {
    const language = button.dataset.save;
    const text = $("detail").querySelector(`[data-language="${language}"]`).value;
    try {
      selected = await request(`/lectures/${lecture.id}/segments/${selected.id}/translations/${language}`, {method: "PATCH", body: JSON.stringify({text, approved: true})});
      upsertSegment(selected);
      render();
      pulseReviewTab("modified");
      toast("Translation saved in Modified");
    } catch (error) {
      toast(`Translation update failed: ${error.message}`);
    }
  });
  $("detail").querySelectorAll("[data-retranslate]").forEach(button => button.onclick = async () => {
    const language = button.dataset.retranslate;
    const provider = $("detail").querySelector(`[data-retranslate-provider="${language}"]`).value;
    const current = selected.translations.find(item => item.language === language);
    if (current?.edited && !window.confirm("Replace the reviewer-edited translation with a new machine translation?")) return;
    if (!await ensureProviderAvailable(provider)) return;
    button.disabled = true;
    button.textContent = "Translating…";
    try {
      selected = await request(`/lectures/${lecture.id}/segments/${selected.id}/translations/retranslate`, {
        method: "POST",
        body: JSON.stringify({language, provider}),
      });
      upsertSegment(selected);
      render();
      pulseReviewTab("modified");
      const result = selected.translations.find(item => item.language === language);
      toast(`Retranslated with ${providerName(result?.provider)}`);
    } catch (error) {
      render();
      toast(`Retranslation failed: ${error.message}`);
    }
  });
  if (canReview) {
    $("save-transcript").onclick = async () => {
      try {
        $("review-console").classList.add("review-processing");
        selected = await request(`/lectures/${lecture.id}/segments/${selected.id}`, {
          method: "PATCH",
          body: JSON.stringify({arabic_text: $("transcript-edit").value}),
        });
        upsertSegment(selected);
        render();
        pulseReviewTab("modified");
        toast("Transcript saved in Modified and retranslated");
      } catch (error) {
        toast(`Transcript update failed: ${error.message}`);
      } finally {
        $("review-console").classList.remove("review-processing");
      }
    };
    const markSelection = async kind => {
      const editor = $("transcript-edit");
      const excerpt = editor.value.slice(editor.selectionStart, editor.selectionEnd).trim();
      if (!excerpt) {
        toast("Select part of the transcript first");
        return;
      }
      try {
        selected = await request(`/lectures/${lecture.id}/segments/${selected.id}/references`, {
          method: "POST",
          body: JSON.stringify({kind, excerpt}),
        });
        upsertSegment(selected);
        render();
        toast(`${kind === "quran" ? "Quran" : "Hadith"} candidates found; review before accepting`);
      } catch (error) {
        toast(error.message);
      }
    };
    $("mark-quran").onclick = () => markSelection("quran");
    $("mark-hadith").onclick = () => markSelection("hadith");
    $("publish").onclick = () => setStatus("published");
    if ($("publish-with-citations")) $("publish-with-citations").onclick = publishWithBestCitations;
    $("reject").onclick = () => setStatus("rejected");
  }
}

async function publishWithBestCitations() {
  if (!selected || decisionInFlight) return;
  const segmentId = selected.id;
  decisionInFlight = segmentId;
  $("review-console").classList.add("review-processing");
  $("detail").querySelectorAll("button").forEach(button => {button.disabled = true;});
  try {
    const updated = await request(`/lectures/${lecture.id}/segments/${segmentId}/references/publish-best`, {
      method: "POST",
    });
    upsertSegment(updated);
    const citationCount = updated.references.filter(reference => reference.suggestion_accepted).length;
    await completeDecision(
      updated,
      "published",
      `${citationCount} citation${citationCount === 1 ? "" : "s"} approved and published; next segment ready`,
    );
  } catch (error) {
    decisionInFlight = null;
    $("review-console").classList.remove("review-processing");
    render();
    toast(`Citation publishing failed: ${error.message}`);
  }
}

function pulseReviewTab(name) {
  const tab = document.querySelector(`[data-review-tab="${name}"]`);
  if (!tab) return;
  tab.classList.remove("tab-updated");
  void tab.offsetWidth;
  tab.classList.add("tab-updated");
  setTimeout(() => tab.classList.remove("tab-updated"), 900);
}

function showDecisionFlash(status) {
  const published = status === "published";
  clearTimeout(flashTimer);
  $("decision-flash").className = `decision-flash show ${status}`;
  $("decision-flash").innerHTML = `<span class="decision-symbol" aria-hidden="true">${published ? "✓" : "×"}</span><span><strong>${published ? "Published" : "Rejected"}</strong><small>${published ? "Sent to the audience" : "Removed from the review queue"}</small></span>`;
  flashTimer = setTimeout(() => {
    $("decision-flash").classList.remove("show");
  }, 1400);
}

async function setStatus(status) {
  if (!selected || decisionInFlight) return;
  const segmentId = selected.id;
  decisionInFlight = segmentId;
  $("review-console").classList.add("review-processing");
  $("detail").querySelectorAll("button").forEach(button => {button.disabled = true;});
  try {
    const updated = await request(`/lectures/${lecture.id}/segments/${segmentId}`, {method: "PATCH", body: JSON.stringify({status})});
    upsertSegment(updated);
    await completeDecision(
      updated,
      status,
      status === "published" ? "Published; next segment ready" : "Rejected; next segment ready",
    );
  } catch (error) {
    decisionInFlight = null;
    $("review-console").classList.remove("review-processing");
    render();
    toast(`Review action failed: ${error.message}`);
  }
}

async function completeDecision(updated, status, message) {
  selected = updated;
  $("detail").classList.add(status === "published" ? "decision-approved" : "decision-rejected");
  showDecisionFlash(status);
  pulseReviewTab(status);
  await new Promise(resolve => setTimeout(resolve, 480));
  selected = null;
  decisionInFlight = null;
  $("review-console").classList.remove("review-processing");
  render();
  $("transcript-edit")?.focus({preventScroll: true});
  toast(message);
}

function syncSessionControls() {
  $("live-moderator").checked = lecture.moderator_enabled;
  $("live-source-language").value = lecture.source_language;
  $("live-target-language").value = lecture.languages[0];
  $("live-whisper-model").value = lecture.whisper_model;
  $("live-transcription-provider").value = lecture.transcription_provider;
  $("live-correction-provider").value = lecture.transcript_correction_provider || "none";
  $("live-translation-provider").value = lecture.translation_provider;
  $("live-privacy-mode").checked = lecture.privacy_mode;
  const hostedAsr = ["huggingface", "speechmatics"].includes(lecture.transcription_provider);
  const fixedModel = ["cohere", "speechmatics"].includes(lecture.transcription_provider);
  for (const option of $("live-whisper-model").options) {
    option.disabled = hostedAsr && ["medium", "small"].includes(option.value);
  }
  $("live-whisper-model").disabled = fixedModel;
  $("asr-route-status").textContent = hostedAsr
    ? "Hosted API · audio fragments leave this device"
    : lecture.transcription_provider === "auto"
      ? "Chooses the first configured provider in ASR_AUTO_PROVIDER_ORDER"
      : lecture.transcription_provider === "cohere"
        ? "Local Arabic-specialized model · audio stays on this device"
    : lecture.transcription_provider === "gemma"
      ? "Local Whisper with a local correction suggestion"
      : "Local processing · audio stays on this device";
  $("asr-route-status").classList.toggle("resolved", hostedAsr);
  const threshold = Math.round((lecture.reference_auto_accept_threshold ?? 0.8) * 100);
  $("live-reference-threshold").value = threshold;
  $("live-reference-threshold-output").textContent = `${threshold}%`;
  $("live-reference-threshold").disabled = lecture.moderator_enabled;
  $("live-threshold-field").classList.toggle("inactive", lecture.moderator_enabled);
  const pauseSeconds = lecture.auto_segmentation_pause_seconds ?? 0.8;
  $("pause-duration").value = pauseSeconds;
  $("pause-duration-output").textContent = `${Number(pauseSeconds).toFixed(1)}s`;
  syncSegmentationControls();
  const translationNames = {auto:"Auto",local:"Argos",microsoft:"Microsoft Translator",google:"Google Translate",deepl:"DeepL",libretranslate:"LibreTranslate",smartcat:"Smartcat",nllb:"Meta NLLB-200",hunyuan:"Hunyuan-MT",gemma:"Gemma"};
  const correction = lecture.transcript_correction_provider === "gemma" ? " · Gemma text correction" : "";
  const privacy = lecture.privacy_mode ? " · privacy mode" : "";
  const transcriptionName = ["whisper", "huggingface", "gemma"].includes(lecture.transcription_provider)
    ? `${ASR_NAMES[lecture.transcription_provider]} ${lecture.whisper_model}`
    : ASR_NAMES[lecture.transcription_provider];
  $("lecture-meta").textContent = `${lecture.speaker} · ${LANGUAGES[lecture.source_language]?.[0]} → ${lecture.languages.map(code => LANGUAGES[code]?.[0] || code).join(", ")} · ${transcriptionName}${correction} · ${translationNames[lecture.translation_provider]}${privacy} · ${lecture.moderator_enabled ? "Moderator review" : "Automatic publishing"}`;
  $("audience-link").href = `/audience?lecture=${lecture.id}`;
  $("download-export").href = `/api/lectures/${lecture.id}/export`;
  syncTranslationRouteStatus();
  render();
}
