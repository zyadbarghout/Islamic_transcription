# Bayān — venue-edge Islamic live captions

Bayān transcribes Arabic Islamic speech, translates it directly into English
and German, protects Quran quotations, and publishes stable captions to projector and mobile
audiences. Version 2 is designed for one venue running on a 16 GB Apple-silicon
Mac, with transient audio and no paid infrastructure requirement.

The original v1 research API and export format remain available as compatibility
adapters behind `ENABLE_LEGACY_API`. New live sessions use `/api/v2`, SQLite, the React studio, 100 ms PCM
streaming, and non-blocking event delivery.

## Realtime delivery and review

New sessions use one tested default (see `docs/evaluation.md`, "The default,
and why"): **Verified** transcription, where Nemotron hears the words live and
Cohere checks each complete caption before it is translated and shown, plus
**Automatic** translation (DeepL with the previous caption as context when
`DEEPL_API_KEY` is set, otherwise local Hy-MT2). Captions are whole sentences of
about 7-10 s and reach the audience about 5 s after their last word. Other
engines are available per session under Advanced.

English and German publish independently in chronological order. Cohere checks
each complete unit in Verified transcription mode while initial translations
run. A meaning-bearing correction updates the same caption, rather than adding
another caption. Identical or cosmetic confirmations reuse translation work.
Failed verification is not labelled verified. Missing audio is never repaired
by inventing an unspoken canonical continuation.

Click a marked phrase to apply the best existing correction. **More alternatives**
reveals additional candidates, reference search, and typing. Additional model
suggestions run only on request, behind initial translations and corrections.
Arabic edits keep previous translations visible while replacements are prepared.
**Hold for review** stops future publication/updates; it cannot retract text
already broadcast. **Pause output** pauses all audience and overlay updates.
The small marker button records the current caption and timings for rehearsal
feedback, without recording audio.

## OBS, structured feeds, and subtitles

1. Prepare a session and open **Outputs** in the studio header.
2. Choose an overlay language, optional Arabic/citation, size, background, and
   safe margins; copy the overlay URL.
3. In OBS add a [Browser Source](https://obsproject.com/kb/browser-source), paste
   the URL, and set its viewport to the recording canvas (for example 1920×1080).
   The page has a transparent background and no studio controls. A bilingual
   overlay waits for both translations of the same source version.

Output links are read-only, scoped to one session, and expire after 24 hours.
**Replace output links** revokes previous output credentials without changing
moderator or audience access. The structured JSON snapshot and WebSocket URLs
are under **Structured text feed**. Consumers should upsert `caption.published`
and `caption.updated` by `(segment_id, locale)` and increasing `revision`, ignore
old event sequences, and replace their state from `stream.snapshot`. Source
versions are immutable; output status is `provisional`, `verified`, `reviewed`,
or `unverified`. Corrections do not replay a passed caption.

Under **Recording alignment**, enter the recording time corresponding to the
current captured-audio position. A second marker supports linear drift correction.
Internal video playback records source positions and discontinuity epochs
automatically. Subtitle export offers Arabic, English, and German SRT/WebVTT,
session or recording timing, and an adjustable offset. ZIP exports include
session-clock subtitles and the sync-marker metadata.

Timestamps describe speech, not when translation completed. They are coarse
semantic-unit intervals, not invented word timestamps. A caption spanning a
video seek/pause cannot be reliably mapped as one interval: recording-clock
export reports this explicitly; use session-clock export or edit the interval
in a subtitle editor. Already burned-in live captions cannot be synchronized
retroactively.

Manual live/video rehearsals remain the acceptance test for speed and accuracy.
The optional sermon research suite is documented in
[`docs/evaluation.md`](docs/evaluation.md); it never runs during live capture.

## What changed in v2

- An `AudioWorklet` resamples the selected input to 16 kHz mono PCM16 and sends
  sequenced 100 ms packets over one persistent WebSocket.
- The browser retains at most 30 seconds of unacknowledged audio in RAM and
  replays it after reconnect. Buffer overflow produces a visible `audio.gap`.
- The edge acknowledges packets when they enter its bounded RAM queue. VAD and
  inference run in a separate worker, so a slow final decode cannot block
  capture. The current utterance remains available for local engine recovery.
- A native FluidAudio/Nemotron edge incrementally consumes 560 ms Core ML
  chunks and keeps its decoder cache between chunks. It emits append-only live
  Arabic and flushes cached frames at an acoustic final; it never retranscribes
  the growing utterance. WhisperKit is an on-demand local alternative and
  recovery adapter, so it does not add to normal startup time.
- Verified mode invokes Cohere once per completed semantic unit, through a
  bounded serial scheduler. Fast mode uses Nemotron alone. Major disagreements
  preserve changed-word alternatives; the initial usable translation need not
  wait for verification in early-delivery sessions.
- Silero ONNX VAD keeps 600 ms of speech pre-roll and finalizes after roughly
  the configured early-silence threshold. Near the eight-second acoustic target
  a shorter stable pause permits handoff, with a twelve-second safeguard.
  Acoustic checkpoints do not own semantic-caption boundaries. If VAD weights are absent,
  readiness explicitly reports the adaptive energy fallback.
- Hy-MT2 1.8B Q4 via `llama.cpp`/Metal is the live translation default.
  English and German are generated directly from Arabic at the same time on
  two dedicated llama.cpp slots. One complete semantic bundle owns both slots,
  with initial work prioritized and verified corrections protected against starvation.
- Exact pinned Quran and strictly verified Hadith spans are corrected and
  protected before machine translation. Eligible aligned excerpts use pinned
  QuranEnc or reviewed HadeethEnc English/German verbatim. Ambiguous matches
  remain ordinary speech and never create a public citation automatically.
- Session text, revisions, decisions, and audit events are durable in SQLite
  WAL mode. Audio is never part of the database or filesystem.
- Audience clients replay deterministically from `after_seq`; bounded per-client
  queues prevent a slow projector or phone from blocking transcription.

## Quick development start

Requirements are Python 3.12, `uv`, Node 22+, and a modern browser.

```bash
cp .env.example .env
make install
make dev
```

Open:

- Moderator: <http://127.0.0.1:8000/>
- Audience: use the QR generated for a prepared session
- Readiness: <http://127.0.0.1:8000/api/v2/health/ready>
- API: <http://127.0.0.1:8000/docs>

Without an ASR or translation sidecar, the studio still supports typed Arabic
input for pipeline and UI testing. It will not enable live capture when the
selected speech engine is unavailable.

### Test with an online video

In **Prepare captions**, change **Capture source** to **Online video URL** and
paste one public video URL, including a YouTube URL. Preparing the session
resolves a browser-playable stream with `yt-dlp`. The video then appears inside
the studio: choose a starting point and press **Go live**. Playback runs at its
normal speed and its audio passes through the same AudioWorklet, audio
WebSocket, VAD, transcription, semantic chunking, verification, reference,
translation, review, and publication path as a microphone.

Pause from the live toolbar before seeking. The resolved remote stream is
proxied only while it plays; Bayān does not download or persist the video or
its audio. Private-network URLs and playlists are rejected.

## Native M1 Pro setup

A Windows PC with an NVIDIA GPU runs the same system under WSL2 (NeMo and
transformers on CUDA instead of Core ML and MLX): see
[docs/windows.md](docs/windows.md).

Do not run inference in Docker on the venue Mac. Install the Core ML/Metal
runtime natively:

```bash
./scripts/install_edge_runtime.sh
./scripts/install_mac_app.sh
```

**Starting and stopping.** Nothing runs, listens or holds a model in memory
until you start it, and nothing starts at login. Open **Bayān** in
Applications (built by `install_mac_app.sh`): it starts everything and opens
the studio; while it runs, the same app offers *Stop Bayān*. From a terminal:
`scripts/bayan.sh start`, `stop` or `status`. Stop ends every service and the
models the API started on demand (Cohere, the voice), so no port stays open.
While Bayān runs, a part that crashes is restarted automatically.

The installer builds Bayān's native FluidAudio/Nemotron edge and its
WhisperKit recovery edge, installs the React bundle and Python environment,
fetches the small Silero ONNX model, and uses an existing or Homebrew
`llama.cpp`.

HY-MT weights are not bundled or downloaded until its license is accepted. Read
the linked Tencent license and, only when appropriate for the venue territory,
run:

```bash
./scripts/install_edge_runtime.sh --accept-hy-mt-license
./scripts/install_mac_app.sh
```

The first Nemotron/Hy-MT2 launch downloads model weights and can take several
minutes. Both native servers load their models before their health endpoints
report ready. The app uses:

- Nemotron 3.5 multilingual 0.6B: FluidAudio, 560 ms cache-aware Core ML
  streaming with the `ar-AR` prompt, port 50062.
- WhisperKit: `large-v3-v20240930_626MB`, started on demand when selected or
  needed for recovery, using CPU+GPU by default on this Mac, port 50060.
- Hy-MT2: `tencent/Hy-MT2-1.8B-GGUF:Q4_K_M`, `llama.cpp`/Metal, port 8081.
- FastAPI: one loopback-only process, port 8780.
- Venue LAN proxy: content-blind system-Python TCP forwarding from HTTP port
  8000 and HTTPS port 8443 to FastAPI. HTTP(S) and WebSockets work through it.

### Phone and hotspot access

While Bayān runs it exposes HTTP port 8000 and HTTPS port 8443 on the
active Wi-Fi, Ethernet, or phone-hotspot address. Readiness detects the current
address whenever the studio loads. The same full moderator studio works on the
phone, including capture, review suggestions, edits, approvals, and publishing.

Phone browsers require trusted HTTPS before they expose the microphone. In the
preflight card, first scan the venue-certificate QR. On iPhone, install the
downloaded profile and then enable full trust for `Bayan Venue Local CA` under
Settings → General → About → Certificate Trust Settings. Then scan the secure
studio QR and allow microphone access. This trust setup is required only once
for the venue CA.

Keep Personal Hotspot active while testing. If reconnecting assigns the Mac a
different address, stop and start Bayān; starting regenerates the server
certificate for the new address. The server
grants one browser an exclusive capture lease while any number of signed-in
moderator devices can review and publish. Starting capture elsewhere shows the
current owner and offers an explicit handoff.

Ports 8000 and 8443 expose the moderator API as well as signed read-only
audience links. Use a trusted hotspot and configure `ADMIN_PASSWORD` before
sharing a venue network with untrusted devices.

### Optional Cohere Arabic transcription model

Cohere Transcribe Arabic is the optional selective accuracy finalizer paired
with Nemotron live text and timing. Its model is Apache-2.0 but gated on
Hugging Face. Sign in, accept the model-access form, then install the pinned MLX
runtime:

```bash
hf auth login
./scripts/install_cohere_asr.sh
```

The installer uses the official 2B Cohere checkpoint and a pinned open-source
MLX-Audio runtime on Apple silicon. The sidecar binds only to
`127.0.0.1:50061`, keeps audio in memory, and serializes Metal inference. It
warms during Balanced-session preflight, runs only for risky semantic units,
and stops at session end or after five idle minutes. It is not installed as an
always-on launch agent.

Cohere remains disabled in the studio until a transient 55–65 second device
check passes both live-hardware gates:

```bash
uv run python scripts/check_cohere_asr.py /path/to/one-minute-arabic.wav
```

Only the timing/memory result is retained. The sample is read in place and is
not copied. Cohere becomes eligible for Balanced mode after the check reports
real-time factor at most 0.7 and total live-stack memory at most 12 GB. It uses
Bayān's single Silero VAD layer because Cohere does not provide word timestamps
and is eager to transcribe silence.

Launch-agent templates and log paths are documented in
[`infra/README.md`](infra/README.md).

## Model selection and privacy

Advanced session settings choose transcription and translation independently.
Nemotron or WhisperKit plus Hy-MT2 keep inference local. Speechmatics can be
selected for cloud transcription; DeepL, Microsoft Translator, Google
Translate, LibreTranslate, and Smartcat can be selected for cloud translation.
Cloud choices stay disabled until their documented environment variables are
configured and the session explicitly allows cloud APIs. Automatic translation
uses DeepL when configured and falls back to Hy-MT2 for a minute whenever DeepL
fails, so a quota or network problem never leaves a caption untranslated.
Transcription always stays local unless Speechmatics is chosen. Choices can be
saved as this browser's defaults; **Use recommended defaults** restores the
tested combination.

## Running a Friday khutbah

Before the khutbah (5 minutes):

1. Use the Mac for captioning only: quit other apps (browsers, chat and video
   apps). The speech models need about 7 GB; when macOS starts swapping,
   recognition stalls and captions arrive late. The readiness list warns about
   low memory or heavy swap; restart the Mac if it does.
2. Open the studio and check the readiness list: Nemotron, Cohere Arabic and a
   translator must be ready. A DeepL quota warning appears when fewer than two
   sermons' worth of characters remain this month.
3. Start a session with the defaults and speak or play 20 seconds of Arabic.
   A caption should appear on an audience phone about 5 s after you stop.

During the khutbah nobody has to do anything; it runs until someone presses
Stop:

- **Every caption is published automatically.** Phones mark one "May contain
  errors" only on evidence of an error: the two speech engines disagree, the
  check found words missing, audio was lost, or a translation failed its
  checks (a name, number or negation lost; another engine is tried first). A
  quoted verse that was misheard only in its negation shows the verse's own
  wording. Marked captions stay in the review queue, where a moderator *may*
  correct one; the audience sees the fix in place.
- Only a moderator's **Hold** (or the "Review every caption" policy under
  Advanced) holds captions back.
- If audio stops arriving, or speech recognition or the voice engine stops,
  the system restarts it by itself and the studio shows a notice.
- **"Cohere check is offline: showing Fast captions"** means the verifier
  stopped; captions keep flowing at Fast-mode accuracy while it restarts, and
  the warning clears by itself.
- **Pause output** stops all audience updates; text already shown stays
  visible.



Local engines bind only to loopback and audience delivery goes through the
venue-LAN proxy. A local-only session makes no cloud inference request. Model
and corpus installation can still require internet access.

## Security

For a venue deployment, set an Argon2 password hash and a stable random signing
secret:

```bash
uv run python -c 'from argon2 import PasswordHasher; print(PasswordHasher().hash(input("Password: ")))'
openssl rand -hex 32
```

Place the results in `.env`:

```dotenv
ADMIN_PASSWORD_HASH='$argon2id$...'
SESSION_SECRET=64-hex-characters
SECURE_COOKIES=true
```

Use `SECURE_COOKIES=true` for phone moderation over venue HTTPS. If no
administrator password is set, authentication is disabled for local
development. A missing `SESSION_SECRET` uses an ephemeral development secret,
so QR and moderator sessions will not survive a restart.

Moderator mutations use an HttpOnly signed session plus a double-submit CSRF
token. Audience QR tokens are signed, read-only, session-scoped, and expire
after 24 hours.

## API/event contract

Primary endpoints:

- `POST /api/v2/sessions`
- `POST /api/v2/sessions/{id}/start`
- `WS /api/v2/sessions/{id}/audio`
- `WS /api/v2/sessions/{id}/events?role=...&after_seq=...`
- `POST /api/v2/segments/{id}/suggestions` for contextual word replacements
- `POST /api/v2/segments/{id}/translations/retry` for failed languages
- `POST /api/v2/segments/{id}/translations/cancel` for a pending language
- `GET /api/v2/segments/{id}/revisions` and the matching restore endpoint
- `PATCH /api/v2/segments/{id}` with `expected_revision`
- explicit publish/reference-accept/end/readiness/liveness/metrics endpoints

New sessions accept `target_locales: ["en", "de"]`. The older
`target_locale: "en"` field remains as a compatibility primary target. Segments
expose `translations`, `translation_providers`, and
`translation_latencies_ms`, keyed by locale; the original `translation` field
continues to mirror English for older clients and exports.

Persisted events include `session_id`, monotonic `seq`, optional `segment_id`,
`revision`, and `occurred_at`. The main types are `asr.partial`, `asr.final`,
`translation.started`, `translation.ready`, `translation.failed`,
`translation.retrying`, `translation.cancelled`, `reference.candidates`,
`reference.resolved`, `segment.bundle_ready`, `segment.review_held`, `segment.review_required`,
`segment.queued`, `segment.published`, `segment.revised`,
`pipeline.degraded`, `pipeline.recovered`, `capture.acquired`,
`capture.handed_off`, and `audio.gap`.

Publication is strictly chronological. A ready caption has the `queued` stage
until every earlier caption is published. If an earlier segment needs review,
later translations may finish in the background but remain invisible to the
audience; publishing the blocker releases subsequent ready captions in order.

Local translation has a 12-second total deadline by default. A transient local
failure is retried once, with a seven-second maximum per attempt. These bounds
are configurable through `HY_MT_TOTAL_TIMEOUT_SECONDS`,
`HY_MT_ATTEMPT_TIMEOUT_SECONDS`, and `HY_MT_MAX_ATTEMPTS`. After the final
attempt the caption is held without publishing an incomplete bundle. Invalid
output—prompt echo, copied Arabic, missing protected spans, empty output, or
truncation—is retried once. German then uses the approved English result as an
exceptional pivot only if direct Arabic-to-German still fails. Recovery
controls remain available in Advanced. Local requests reuse stable
locale-specific llama.cpp slots and Hy-MT2's official source/background
delimiters.

The normal review window starts only after Arabic, English, German, and the
reference decision are all ready. For five seconds the only primary action is
**Hold for review**. Otherwise the complete bundle publishes in speech order.
Holding reveals correction, source selection, publish, and discard tools.

The local reference index supports the complete nine-collection ODbL
Open-Hadith-Data snapshot and pinned HadeethEnc reviewed English/German. Import
or refresh them with:

```bash
uv run --group data python scripts/import_open_hadith_data.py
uv run --group data python scripts/import_quranlab_hadith.py
uv run python scripts/import_hadith_npm_english.py
uv run python scripts/sync_hadeethenc_translation.py --locale de --edition v1.52.0
```

These are explicit synchronization jobs; live matching performs no network
requests. Future reviewed bilingual corpora must pass the detached Ed25519
manifest verifier in `scripts/import_signed_hadith_corpus.py`.

The binary audio envelope is little-endian:

| Bytes | Value |
| --- | --- |
| 0–3 | packet sequence (`uint32`) |
| 4–11 | browser monotonic timestamp in ms (`float64`) |
| 12 | flags (`bit 1` means client buffer overflow) |
| 13– | 16 kHz mono PCM16, normally 3,200 bytes |

## Fast reviewer workflow

Every Arabic, English, and German word in a review card is selectable. Click a
word to open a short list of contextual replacements, then click an option or
press its number key to apply it. **Type a replacement** turns only the selected
word or expanded phrase into an in-place input using the caption's existing
font size and line height; Enter saves it. The card keeps one-step undo, and the
full-caption editor remains available for unusual cases.

Arabic candidates come from venue phrase hints, the versioned Islamic
terminology list, accepted local reference candidates, and neighboring words in
the pinned Quran corpus. After selecting a word, the reviewer can expand left
or right to review a phrase of up to eight words. English and German phrase
alternatives use the complete Arabic source plus the target-language text before
and after the selection. Every choice previews the resulting full sentence
before it is applied. Each choice shows its source and reason; the application
does not invent confidence scores.

Keyboard review uses `J`/`K` to move through the ordered queue, `N` to return to
the next publishable caption, `Alt+Enter` to publish it, `Alt+L` to pause or
resume capture, number keys for suggestions, brackets to expand a selection,
and Command/Ctrl+Z for the last inline replacement. Each card exposes meaningful
text revisions for restoration. If another moderator saves first, the editor
shows both versions and offers keep-mine, use-latest, or continue-merging
choices.

Applying an Arabic replacement re-runs translation and reference detection.
Applying an English or German replacement returns the segment to review so the
moderator can verify and publish it. Both suggestions and edits carry
`expected_revision`, so a stale browser cannot overwrite a newer moderator
change. Word suggestions are convenience candidates only: they never establish
a Quran or Hadith citation, and uncertain sacred text still requires reference
review.

Quran and Hadith candidates show the transcribed words beside the aligned
canonical Arabic passage. **Use canonical wording** replaces only that detected
span and re-runs both translations. For Hadith, the replacement is enabled only
when the selected HadeethEnc record contains reviewed renderings for every live
audience language. The output uses a verbatim clause-sized excerpt aligned to
what the speaker actually quoted; it never substitutes the full translation of
a long Hadith for a short quotation. **Keep wording · accept citation** records
the citation without changing the transcript.

The pinned corpus import is repeatable:

```bash
uv sync --group data
uv run --group data python scripts/import_quranlab_hadith.py
```

It imports the public-domain Arabic text and numbering of the nine standard
collections for detection, then aligns the open-with-attribution HadeethEnc
Arabic/English/German layer for reviewed excerpts. During this explicit import
job only, it caches HadeethEnc's structured bibliographic field so citations
use the original collection and number (for example, `Sahih Muslim 671`);
HadeethEnc remains the wording/translation provenance, not the displayed
reference. Missing or ambiguous numbers remain visibly unresolved. No external
Hadith request occurs during a live session. Full-collection copyrighted
translations are deliberately excluded. See
`datasets/hadith/quranlab/NOTICE.md`.

The explicit `import_hadith_npm_english.py` synchronization job additionally
imports the pinned offline `hadith` npm corpus. The upstream package contains
50,495 human English renderings across 16 collections; 47,206 have a compatible
Arabic source row and are imported into this index, including eight of the nine
local reference collections. Its Musnad Ahmad snapshot is partial and it does
not contain Sunan al-Darimi or German text. The separate HadeethEnc API sync
keeps all 590 currently published reviewed German records current without
putting any network request on the live path. See
`datasets/hadith/faressoft/NOTICE.md`.

## Data and privacy

- Production audio exists only in bounded browser/server RAM.
- No v2 table, request log, or metric contains audio.
- Final transcript text and audit history remain local until explicitly deleted
  or exported.
- The bundled Tanzil Quran and pinned QuranEnc English are indexed locally.
- External Quran/Hadith services are never called from the v2 publication path.
- Hadith detection uses the local Arabic index. Strict unique matches may attach
  a citation automatically; ambiguous matches remain ordinary speech. German
  canonical text comes from HadeethEnc where available, while the expanded
  human English layer supplies collection coverage beyond HadeethEnc.

The v1 compatibility upload endpoints can still write audio for old research
workflows. Do not use those endpoints in production. The automated v2 privacy
test verifies that the new live path creates no audio artifact.

## Validation

```bash
make typecheck
make test
```

The test suite covers ordering/replay, optimistic revisions, slow-client queue
isolation, local-engine failure behavior, reference policy, restart persistence,
and the no-audio-artifact invariant. The Playwright suite under `frontend-live/`
checks moderator and audience desktop/mobile layouts:

```bash
npm run test:e2e --prefix frontend-live
```

For a rehearsal, verify the app's visible timings against the actual venue
constraints: Arabic partials near 1 second, final Arabic within 2.5 seconds of
the endpoint, and audience English within 5 seconds. Formal benchmark output is
optional research material and is not a release gate.

After models are installed, run the real-time two-hour memory/queue soak. An
optional WAV is read and looped in memory; it is never copied:

```bash
uv run python scripts/soak_live_stack.py --sample /path/to/rehearsal-16k-mono.wav
```

The harness fails above 12 GB live-stack RSS or when client event queues grow
continuously.

## Legacy compatibility

The old `/api/lectures`, `/ws/lectures`, ZIP/TXT exports, vanilla frontends, CPU
`faster-whisper`, Hugging Face ASR, Gemma correction, and multi-provider
translation adapters remain in the repository for migration and offline
experiments. They are not selected by `/api/v2` and should not be treated as the
production live path.

Public release is still contingent on repository licensing, model-license
review, required Quran attribution, and permission for any Hadith corpus used at
the venue.
