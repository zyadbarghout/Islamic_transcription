const params = new URLSearchParams(location.search);
const NAMES = {ar:"Arabic",en:"English",de:"Deutsch",fr:"Français",tr:"Türkçe",ur:"Urdu",id:"Indonesian",ms:"Malay"};
let lectureId = params.get("lecture");
let lecture = null;
let language = localStorage.getItem("iltp-language") || "en";
let segments = [];
let followLive = true;
let unseenCount = 0;
let adjustingScroll = false;
const feed = document.getElementById("feed");
const stream = document.getElementById("stream");
const jumpLatest = document.getElementById("jump-latest");

function formatTimestamp(seconds) {
  const value = Math.max(0, Math.round(seconds || 0));
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}

function escapeHtml(value = "") {
  return String(value).replace(/[&<>'"]/g, character => ({
    "&":"&amp;", "<":"&lt;", ">":"&gt;", "'":"&#39;", '"':"&quot;",
  })[character]);
}

function publishedSegments() {
  return segments.filter(segment => segment.status === "published");
}

function updateLatestButton() {
  jumpLatest.classList.toggle("hidden", followLive && unseenCount === 0);
  jumpLatest.textContent = unseenCount ? `Latest · ${unseenCount} new` : "Latest";
}

function scrollToLatest(behavior = "smooth") {
  followLive = true;
  unseenCount = 0;
  updateLatestButton();
  adjustingScroll = true;
  window.scrollTo({top: 0, behavior});
  window.setTimeout(() => {adjustingScroll = false;}, behavior === "smooth" ? 500 : 0);
}

function syncLecture() {
  document.getElementById("speaker").textContent = `${lecture.title} · ${lecture.speaker} · ${NAMES[lecture.source_language] || lecture.source_language} → ${lecture.languages.map(code => NAMES[code] || code).join(", ")}`;
  if (!lecture.languages.includes(language)) language = lecture.languages[0];
  document.getElementById("language").innerHTML = lecture.languages.map(code => `<option value="${escapeHtml(code)}" ${code === language ? "selected" : ""}>${escapeHtml(NAMES[code] || code)}</option>`).join("");
  document.getElementById("welcome-message").textContent = lecture.moderator_enabled
    ? "Waiting for the moderator to approve and publish a translation."
    : "Waiting for the next completed sentence and translation.";
}

async function initialize() {
  if (!lectureId) {
    const lectures = await fetch("/api/lectures").then(response => response.json());
    lectureId = lectures.at(-1)?.id;
  }
  if (!lectureId) return setTimeout(initialize, 2000);
  lecture = await fetch(`/api/lectures/${lectureId}`).then(response => response.json());
  syncLecture();
  segments = await fetch(`/api/lectures/${lectureId}/segments`).then(response => response.json());
  render();
  scrollToLatest("auto");
  connect();
}

function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/lectures/${lectureId}`);
  ws.onopen = () => {document.getElementById("connection").textContent = "Live connection";};
  ws.onclose = () => {
    document.getElementById("connection").textContent = "Reconnecting…";
    setTimeout(connect, 1500);
  };
  ws.onmessage = ({data}) => {
    const event = JSON.parse(data);
    if (event.type === "lecture_updated") {
      lecture = event.payload;
      syncLecture();
      render();
      return;
    }
    const incoming = event.payload;
    if (!incoming.id) return;
    const index = segments.findIndex(item => item.id === incoming.id);
    const wasPublished = index >= 0 && segments[index].status === "published";
    const isNewPublication = incoming.status === "published" && !wasPublished;
    const previousHeight = document.documentElement.scrollHeight;
    const previousScroll = window.scrollY;
    if (index >= 0) segments[index] = incoming; else segments.push(incoming);
    render();
    requestAnimationFrame(() => {
      if (isNewPublication && followLive) {
        scrollToLatest("smooth");
      } else if (isNewPublication) {
        unseenCount += 1;
        updateLatestButton();
        adjustingScroll = true;
        const addedHeight = document.documentElement.scrollHeight - previousHeight;
        window.scrollTo({top: previousScroll + Math.max(0, addedHeight), behavior: "auto"});
        requestAnimationFrame(() => {adjustingScroll = false;});
      }
    });
  };
}

function render() {
  const published = publishedSegments();
  document.getElementById("welcome").classList.toggle("hidden", published.length > 0);
  stream.classList.toggle("hidden", published.length === 0);
  document.getElementById("segment-summary").textContent = `${published.length} translated ${published.length === 1 ? "segment" : "segments"}`;
  feed.innerHTML = [...published].reverse().map((segment, index) => {
    const translation = segment.translations.find(item => item.language === language) || segment.translations[0];
    const refs = segment.references.filter(reference => reference.status === "admin_approved" || reference.status === "auto_applied");
    const banners = refs.map(reference => `<div class="reference-banner ${escapeHtml(reference.kind)}"><strong>${reference.kind === "quran" ? "QURAN VERSE" : "HADITH"}</strong><span>${escapeHtml(reference.title)} · ${escapeHtml(reference.reference)}</span></div>`).join("");
    return `<article class="entry ${refs[0] ? `entry-${escapeHtml(refs[0].kind)}` : ""}" data-segment-id="${escapeHtml(segment.id)}">
      <div class="entry-meta"><span>${formatTimestamp(segment.start_seconds)} → ${formatTimestamp(segment.end_seconds)}</span>${index === 0 ? '<strong class="latest-marker">Latest</strong>' : ""}</div>
      ${banners}
      <p class="arabic" dir="auto">${escapeHtml(segment.arabic_text)}</p>
      <p class="translation">${escapeHtml(translation?.text || "Translation unavailable")}</p>
    </article>`;
  }).join("");
}

window.addEventListener("scroll", () => {
  if (adjustingScroll) return;
  const atLatest = window.scrollY < 120;
  if (atLatest) {
    followLive = true;
    unseenCount = 0;
  } else {
    followLive = false;
  }
  updateLatestButton();
}, {passive: true});

jumpLatest.onclick = () => scrollToLatest();
document.getElementById("language").onchange = event => {
  language = event.target.value;
  localStorage.setItem("iltp-language", language);
  render();
};
document.getElementById("theme").onclick = () => document.body.classList.toggle("dark");
document.getElementById("size").onclick = () => document.body.classList.toggle("large");
initialize();
