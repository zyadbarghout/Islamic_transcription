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

async function updateSession(patch) {
  lecture = await request(`/lectures/${lecture.id}`, {method: "PATCH", body: JSON.stringify(patch)});
  syncSessionControls();
}

async function preloadSelectedAsr() {
  if (!lecture) return;
  const form = new FormData();
  form.append("provider", lecture.transcription_provider);
  form.append("model", lecture.whisper_model);
  form.append("lecture_id", lecture.id);
  $("audio-status").textContent = `Preparing ${ASR_NAMES[lecture.transcription_provider]} now…`;
  try {
    const response = await fetch(`${api}/asr/warmup`, {method: "POST", body: form});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Model preparation failed");
    $("audio-status").textContent = `${ASR_NAMES[payload.provider] || payload.provider} ready · ${(payload.duration_ms / 1000).toFixed(1)}s warmup.`;
  } catch (error) {
    $("audio-status").textContent = `Preparation failed: ${error.message}`;
  }
}

async function refreshAudioInputs(requestPermission = false) {
  try {
    if (requestPermission && navigator.mediaDevices?.getUserMedia) {
      const permissionStream = await navigator.mediaDevices.getUserMedia({audio: true});
      permissionStream.getTracks().forEach(track => track.stop());
    }
    const devices = await navigator.mediaDevices.enumerateDevices();
    const inputs = devices.filter(device => device.kind === "audioinput");
    $("audio-input").innerHTML = `<option value="">Default microphone</option>` + inputs.map((device, index) =>
      `<option value="${escapeHtml(device.deviceId)}">${escapeHtml(device.label || `Microphone ${index + 1}`)}</option>`
    ).join("");
    $("audio-status").textContent = inputs.length ? `${inputs.length} audio input${inputs.length === 1 ? "" : "s"} available.` : "Default microphone available.";
  } catch (error) {
    $("audio-status").textContent = "Microphone access is unavailable until permission is granted.";
  }
}

async function openSelectedInput() {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("Audio input is not supported in this browser.");
  if (audioStream) audioStream.getTracks().forEach(track => track.stop());
  const deviceId = $("audio-input").value;
  const audioConstraints = {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
    channelCount: 1,
    sampleRate: 48000,
    ...(deviceId ? {deviceId: {exact: deviceId}} : {}),
  };
  audioStream = await navigator.mediaDevices.getUserMedia({audio: audioConstraints});
  const label = audioStream.getAudioTracks()[0]?.label || "Default microphone";
  $("audio-status").textContent = `Listening to ${label}.`;
}

function segmentationMode() {
  return $("segmentation-mode").value;
}

function segmentationPauseSeconds() {
  return Number($("pause-duration")?.value || lecture?.auto_segmentation_pause_seconds || 0.8);
}

function segmentationPauseLabel() {
  return `${segmentationPauseSeconds().toFixed(1)}s`;
}

function syncSegmentationControls() {
  const manual = segmentationMode() === "manual";
  const pauseLabel = segmentationPauseLabel();
  document.querySelector(".composer")?.classList.toggle("manual-mode", manual);
  $("pause-duration").disabled = manual;
  $("pause-duration-field").classList.toggle("inactive", manual);
  $("fragment-button").disabled = !manual || !listening;
  $("fragment-button").textContent = manual ? "Transcribe fragment now" : "Auto segmentation active";
  $("fragment-help").textContent = manual
    ? "Manual cutting active · press at a sentence boundary"
    : `Automatic cutting active · ${pauseLabel} pause`;
  $("waveform-status").textContent = listening
    ? (manual ? "MANUAL CUTTING · LIVE" : `AUTO ${pauseLabel.toUpperCase()} PAUSE · LIVE`)
    : (manual ? "MANUAL CUTTING READY" : `AUTO ${pauseLabel.toUpperCase()} PAUSE READY`);
}

function drawWaveform(samples, rms = 0, threshold = 0.012) {
  const canvas = $("waveform");
  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#102b23";
  context.fillRect(0, 0, width, height);
  context.strokeStyle = "rgba(255,255,255,.07)";
  context.lineWidth = 1;
  for (let x = 0; x < width; x += width / 12) {
    context.beginPath();
    context.moveTo(x, 0);
    context.lineTo(x, height);
    context.stroke();
  }
  context.strokeStyle = rms > threshold ? "#56d6a4" : "#91ab9f";
  context.lineWidth = 2;
  context.beginPath();
  const step = Math.max(1, Math.floor(samples.length / width));
  for (let x = 0; x < width; x += 1) {
    const amplitude = ((samples[x * step] ?? 128) - 128) / 128;
    const y = height / 2 + amplitude * height * .43;
    if (x === 0) context.moveTo(x, y); else context.lineTo(x, y);
  }
  context.stroke();
  if (Date.now() - recentCutAt < 1000) {
    context.fillStyle = "#d1a958";
    context.fillRect(width - 4, 0, 4, height);
  }
  $("waveform-time").textContent = listening
    ? formatPreciseTimestamp((Date.now() - listeningStartedAt) / 1000)
    : "00:00.0";
}

function resetWaveform() {
  drawWaveform(new Uint8Array(900).fill(128));
}

async function uploadAudio(blob, offsetSeconds = 0) {
  if (!blob.size || blob.size < 1000) return;
  const container = blob.type.split(";")[0];
  const extension = {
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
  }[container] || "webm";
  const form = new FormData();
  form.append("audio", blob, `audio-${Date.now()}.${extension}`);
  form.append("offset_seconds", String(offsetSeconds));
  $("audio-status").textContent = "Transcribing the latest audio…";
  const response = await fetch(`${api}/lectures/${lecture.id}/audio/transcribe`, {method: "POST", body: form});
  if (!response.ok) {
    const raw = await response.text();
    try {
      throw new Error(JSON.parse(raw).detail || raw);
    } catch (error) {
      if (error instanceof SyntaxError) throw new Error(raw || `Transcription failed (${response.status})`);
      throw error;
    }
  }
  const created = await response.json();
  const timing = response.headers.get("Server-Timing") || "";
  const total = Number(timing.match(/total;dur=([\d.]+)/)?.[1] || 0);
  const provider = response.headers.get("X-ASR-Provider");
  const performanceText = total ? ` in ${(total / 1000).toFixed(2)}s${provider ? ` via ${ASR_NAMES[provider] || provider}` : ""}` : "";
  $("audio-status").textContent = created.length ? `Created ${created.length} timestamped segment${created.length === 1 ? "" : "s"}${performanceText}.` : `No speech detected${performanceText}. Still listening…`;
  $("waveform-status").textContent = created.length
    ? `Transcribed ${created.length} fragment${created.length === 1 ? "" : "s"}; listening continues.`
    : "No clear speech found in that fragment; listening continues.";
}

function startCapture() {
  if (!listening || mediaRecorder?.state === "recording") return;
  const chunks = [];
  const captureStartedAt = Date.now();
  activeCaptureStartedAt = captureStartedAt;
  captureHasSpeech = false;
  manualCutRequested = false;
  const preferredType = [
    "audio/webm;codecs=opus",
    "audio/ogg;codecs=opus",
    "audio/mp4;codecs=mp4a.40.2",
    "audio/mp4",
  ].find(type => MediaRecorder.isTypeSupported(type));
  const recorderOptions = {audioBitsPerSecond: 128000, ...(preferredType ? {mimeType: preferredType} : {})};
  const recorder = new MediaRecorder(audioStream, recorderOptions);
  mediaRecorder = recorder;
  recorder.ondataavailable = event => {if (event.data.size) chunks.push(event.data);};
  recorder.onstop = () => {
    const shouldUpload = manualCutRequested || captureHasSpeech;
    const blob = new Blob(chunks, {type: recorder.mimeType || preferredType || "application/octet-stream"});
    const offset = Math.max(0, (captureStartedAt - listeningStartedAt) / 1000);
    if (listening) startCapture();
    if (shouldUpload && blob.size > 1000) {
      uploadQueue = uploadQueue
        .then(() => uploadAudio(blob, offset))
        .catch(error => {$("audio-status").textContent = `Transcription failed: ${error.message}`;});
    }
  };
  recorder.start(250);
}

function cutCapture(manual = false) {
  if (mediaRecorder?.state === "recording") {
    manualCutRequested = manual;
    mediaRecorder.stop();
    recentCutAt = Date.now();
    $("audio-status").textContent = manual ? "Manual fragment captured. Transcribing…" : "Pause detected. Transcribing…";
    $("waveform-status").textContent = "CUT · fragment queued for transcription";
  }
}

function monitorVoiceActivity() {
  if (!listening || !audioAnalyser) return;
  const samples = new Uint8Array(audioAnalyser.fftSize);
  audioAnalyser.getByteTimeDomainData(samples);
  let energy = 0;
  for (const sample of samples) {
    const amplitude = (sample - 128) / 128;
    energy += amplitude * amplitude;
  }
  const rms = Math.sqrt(energy / samples.length);
  const now = Date.now();
  const speechThreshold = Math.max(0.012, noiseFloor * 2.8);
  drawWaveform(samples, rms, speechThreshold);
  if (!captureHasSpeech && rms < speechThreshold) {
    noiseFloor = noiseFloor * 0.98 + rms * 0.02;
  }
  if (rms > speechThreshold) {
    lastSpeechAt = now;
    if (!captureHasSpeech) {
      captureHasSpeech = true;
      $("audio-status").textContent = segmentationMode() === "manual"
        ? "Speech detected. Press Transcribe fragment now at the sentence boundary."
        : "Speech detected. Waiting for a natural pause…";
      $("waveform-status").textContent = segmentationMode() === "manual" ? "SPEECH · press to cut" : `SPEECH · watching for ${segmentationPauseLabel()} pause`;
    }
  }
  if (mediaRecorder?.state === "recording" && captureHasSpeech && segmentationMode() === "auto") {
    const speechDuration = now - lastSpeechAt;
    if (speechDuration > segmentationPauseSeconds() * 1000 || now - activeCaptureStartedAt > 30000) cutCapture(false);
  } else if (mediaRecorder?.state === "recording" && !captureHasSpeech && now - activeCaptureStartedAt > 30000) {
    mediaRecorder.stop();
  }
  vadFrame = requestAnimationFrame(monitorVoiceActivity);
}

function startVoiceActivityDetection() {
  audioContext = new AudioContext();
  audioAnalyser = audioContext.createAnalyser();
  audioAnalyser.fftSize = 2048;
  audioContext.createMediaStreamSource(audioStream).connect(audioAnalyser);
  monitorVoiceActivity();
}

async function toggleListening() {
  if (listening) {
    cancelAnimationFrame(vadFrame);
    if (captureHasSpeech) cutCapture(segmentationMode() === "manual");
    else if (mediaRecorder?.state === "recording") mediaRecorder.stop();
    audioContext?.close();
    audioStream?.getTracks().forEach(track => track.stop());
    listening = false;
    document.querySelector(".audio-console")?.classList.remove("listening");
    $("listen").textContent = "Start listening";
    $("audio-status").textContent = "Listening stopped.";
    syncSegmentationControls();
    resetWaveform();
    return;
  }
  try {
    await openSelectedInput();
    if (!window.MediaRecorder) throw new Error("Audio recording is not supported in this browser.");
    listening = true;
    listeningStartedAt = Date.now();
    document.querySelector(".audio-console").classList.add("listening");
    $("listen").textContent = "Stop listening";
    $("audio-status").textContent = segmentationMode() === "manual"
      ? "Listening continuously. Press Transcribe fragment now at a sentence boundary."
      : "Listening for speech. A natural pause will trigger transcription.";
    syncSegmentationControls();
    startCapture();
    startVoiceActivityDetection();
  } catch (error) {
    $("audio-status").textContent = error.name === "NotAllowedError"
      ? "Microphone permission denied. Allow microphone access in the browser, then try again."
      : `Unable to start microphone: ${error.message}`;
    toast(error.message);
  }
}

$("lecture-form").onsubmit = async (event) => {
  event.preventDefault();
  try {
    lecture=await request("/lectures",{method:"POST",body:JSON.stringify({
      title:$("title").value,
      speaker:$("speaker").value,
      source_language:$("source-language").value,
      languages:[$("target-language").value],
      moderator_enabled:$("moderator-enabled").checked,
      whisper_model:$("whisper-model").value,
      transcription_provider:$("transcription-provider").value,
      transcript_correction_provider:$("correction-provider").value,
      translation_provider:$("translation-provider").value,
      privacy_mode:$("privacy-mode").checked,
      reference_auto_accept_threshold:Number($("reference-threshold").value) / 100,
    })});
  } catch (error) {
    toast(error.message);
    return;
  }
  $("setup").classList.add("hidden"); $("studio").classList.remove("hidden");
  $("lecture-title").textContent=lecture.title;
  history.replaceState({}, "", `/?lecture=${lecture.id}`);
  syncSessionControls(); connect(); preloadSelectedAsr(); await refreshAudioInputs(false);
};

function syncSetupAsrControls() {
  const provider = $("transcription-provider").value;
  const hosted = ["huggingface", "speechmatics"].includes(provider);
  $("whisper-model").disabled = ["cohere", "speechmatics"].includes(provider);
  for (const option of $("whisper-model").options) {
    option.disabled = hosted && ["medium", "small"].includes(option.value);
  }
  if (hosted && ["medium", "small"].includes($("whisper-model").value)) {
    $("whisper-model").value = "large-v3";
  }
}

$("segment-form").onsubmit = (event) => {
  event.preventDefault();
  if (segmentationMode() !== "manual" || !listening) return;
  cutCapture(true);
};
$("seed").onclick = async () => {
  const created = await request(`/lectures/${lecture.id}/demo`, {method:"POST"});
  for (const segment of created) {
    const index = segments.findIndex(item => item.id === segment.id);
    if (index >= 0) segments[index] = segment; else segments.push(segment);
  }
  render();
  toast("Demo transcript loaded");
};
$("live-moderator").onchange = event => updateSession({moderator_enabled: event.target.checked});
$("live-reference-threshold").oninput = event => {
  $("live-reference-threshold-output").textContent = `${event.target.value}%`;
};
$("live-reference-threshold").onchange = event => {
  updateSession({reference_auto_accept_threshold: Number(event.target.value) / 100});
};
$("reference-threshold").oninput = event => {
  $("reference-threshold-output").textContent = `${event.target.value}%`;
};
$("live-source-language").onchange = event => updateSession({source_language: event.target.value});
$("live-target-language").onchange = event => updateSession({languages: [event.target.value]});
$("live-privacy-mode").onchange = async event => {
  if (event.target.checked && ["huggingface", "speechmatics"].includes(lecture.transcription_provider)) {
    event.target.checked = false;
    toast("Choose Local Whisper before enabling Privacy mode");
    return;
  }
  await updateSession({privacy_mode: event.target.checked});
};
$("live-whisper-model").onchange = async event => {
  await updateSession({whisper_model: event.target.value});
  preloadSelectedAsr();
};
$("live-transcription-provider").onchange = async event => {
  const requestedProvider = event.target.value;
  if (["huggingface", "speechmatics"].includes(requestedProvider)) {
    if (lecture.privacy_mode) {
      event.target.value = lecture.transcription_provider;
      toast("Turn off Privacy mode before using hosted transcription");
      return;
    }
    const health = await fetch("/health").then(response => response.json());
    const providerAvailable = requestedProvider === "huggingface"
      ? health.huggingface_whisper.available
      : health.speechmatics.available;
    if (!providerAvailable) {
      event.target.value = lecture.transcription_provider;
      toast(requestedProvider === "huggingface"
        ? "Configure an HF token with Inference Providers permission first"
        : "Configure SPEECHMATICS_API_KEY first");
      return;
    }
    if (requestedProvider === "huggingface" && ["medium", "small"].includes(lecture.whisper_model)) {
      await updateSession({transcription_provider: "huggingface", whisper_model: "large-v3"});
      $("audio-status").textContent = "Hugging Face Whisper Large v3 selected. Audio fragments will be processed remotely.";
      return;
    }
  }
  if (requestedProvider === "cohere") {
    const health = await fetch("/health").then(response => response.json());
    if (!health.cohere_arabic.configured) {
      event.target.value = lecture.transcription_provider;
      toast(health.cohere_arabic.reason || "Cohere Arabic is not configured");
      return;
    }
  }
  if (event.target.value === "gemma") {
    const health = await fetch("/health").then(response => response.json());
    if (!health.gemma_audio.available) {
      event.target.value = lecture.transcription_provider;
      toast("Start local Ollama and install a Gemma model first");
      return;
    }
  }
  await updateSession({transcription_provider: requestedProvider});
  preloadSelectedAsr();
};
$("live-correction-provider").onchange = async event => {
  if (event.target.value === "gemma") {
    const health = await fetch("/health").then(response => response.json());
    if (!health.translation.gemma) {
      event.target.value = lecture.transcript_correction_provider || "none";
      toast("Start local Ollama and install a Gemma model first");
      return;
    }
  }
  updateSession({transcript_correction_provider: event.target.value});
};
$("live-translation-provider").onchange = async event => {
  const requestedProvider = event.target.value;
  if (!await ensureProviderAvailable(requestedProvider)) {
    event.target.value = lecture.translation_provider;
    return;
  }
  updateSession({translation_provider: requestedProvider});
};
$("refresh-inputs").onclick = () => refreshAudioInputs(true);
$("listen").onclick = toggleListening;
$("segmentation-mode").onchange = () => {
  syncSegmentationControls();
  $("audio-status").textContent = segmentationMode() === "manual"
    ? "Manual segmentation selected. Start listening, then cut each sentence with the button."
    : `Automatic segmentation selected. A ${segmentationPauseLabel()} pause will cut the fragment.`;
  toast(segmentationMode() === "manual" ? "Manual audio cutting enabled" : `Automatic ${segmentationPauseLabel()} pause cutting enabled`);
};
$("pause-duration").oninput = event => {
  $("pause-duration-output").textContent = `${Number(event.target.value).toFixed(1)}s`;
  syncSegmentationControls();
};
$("pause-duration").onchange = event => {
  updateSession({auto_segmentation_pause_seconds: Number(event.target.value)});
};
$("audio-file").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    $("audio-status").textContent = `Transcribing ${file.name}…`;
    await uploadAudio(file, 0);
  } catch (error) {
    $("audio-status").textContent = `Transcription failed: ${error.message}`;
  } finally {
    event.target.value = "";
  }
};

document.querySelectorAll("[data-review-tab]").forEach(button => {
  button.onclick = () => {
    activeReviewTab = button.dataset.reviewTab;
    const candidates = activeReviewTab === "queue"
      ? pendingSegments()
      : activeReviewTab === "published"
        ? segments.filter(segment => segment.status === "published")
        : activeReviewTab === "rejected"
          ? segments.filter(segment => segment.status === "rejected")
          : segments.filter(isModified);
    selected = candidates.at(-1) || null;
    render();
  };
});

async function resumeSession() {
  const lectureId = new URLSearchParams(location.search).get("lecture");
  if (!lectureId) return;
  try {
    lecture = await request(`/lectures/${lectureId}`);
    segments = await request(`/lectures/${lectureId}/segments`);
    $("setup").classList.add("hidden"); $("studio").classList.remove("hidden");
    $("lecture-title").textContent=lecture.title;
    syncSessionControls(); connect(); await refreshAudioInputs(false);
  } catch {
    history.replaceState({}, "", "/");
  }
}

initializeLanguageMenus();
$("transcription-provider").onchange = syncSetupAsrControls;
syncSetupAsrControls();
syncSegmentationControls();
resetWaveform();
resumeSession();
