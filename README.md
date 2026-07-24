# Islamic Live Translation Platform

ILTP is a local-first moderation studio for live Islamic lectures. It records or
accepts audio, transcribes Arabic speech, translates each segment, identifies
possible Quran and Hadith quotations against local corpora, and publishes
reviewed text to an audience display over WebSockets.

This repository is a working research MVP. It is suitable for local evaluation
and supervised pilot sessions, but it is **not yet suitable for an untrusted
public deployment**. Lecture state is held in memory, and authentication,
authorization, durable session storage, rate limiting, and production
observability have not been implemented.

## Features

- Hosted Hugging Face Whisper transcription with timestamped segments and explicit provenance
- Local `faster-whisper` fallback with Arabic hotwords and recent context
- Optional Gemma transcript-correction suggestions using the previous two segments
- Offline and hosted translation adapters: Argos, Hunyuan-MT, NLLB, Gemma,
  LibreTranslate, DeepL, Microsoft, Google, and Smartcat
- Local Quran and Hadith search with canonical text, provenance, confidence, and
  reviewer acceptance
- Reviewer queue with publish, reject, modified, and completed views
- Configurable automatic citation threshold, defaulting to 80%
- Live audience display with language selection, RTL Arabic, and accessibility controls
- Complete newest-first audience history with live-follow and return-to-latest controls
- Per-language retranslation with an explicit engine and visible provider provenance
- ZIP export with reviewable HTML, TXT, JSON, Arabic/translation SRT tracks, and
  original uploaded audio fragments
- Reproducible transcription, translation, end-to-end, and reference benchmarks

## Requirements

- Python 3.12
- Git and `curl`
- About 3 GB free for Python packages and a local Whisper model; hosted Whisper
  avoids the model download. Hunyuan-MT and NLLB need considerably more.
- A modern Chromium, Firefox, or Safari browser with microphone permission for
  live capture
- Apple Silicon is recommended for the optional MLX Hunyuan server

## Installation

No API key is required for the fully local Arabic-to-English path. Run all
commands below from the repository root.

### 1. Clone and create the Python environment

```bash
git clone https://github.com/zyadbarghout/Islamic_transcription.git
cd Islamic_transcription
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements-dev.txt
cp .env.example .env
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`. The helper shell scripts are written for macOS or
Linux; their underlying Python commands can be run manually on Windows.

### 2. Install the basic offline translation model

Argos is the smallest fallback and is enough to exercise the complete local
workflow:

```bash
python scripts/install_argos_models.py ar en
```

Additional target languages can be listed after `en`, although model
availability varies by language pair.

### 3. Prepare the reference data

The Uthmani Quran text and verified QuranEnc English translation are bundled.
For the optional Hadith retrieval corpora, run:

```bash
./scripts/fetch_reference_data.sh
```

This downloads external repositories into ignored dataset directories. Review
their licenses before redistributing them.

### 4. Start the application

```bash
source .venv/bin/activate
make dev
```

The server listens on `http://127.0.0.1:8000`. On the first run, refresh the
local reference index in a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/api/references/import
```

Open:

- [Moderator studio](http://127.0.0.1:8000/) for capture, review, citation, and publication
- [Audience display](http://127.0.0.1:8000/audience) for the live translated feed
- [OpenAPI documentation](http://127.0.0.1:8000/docs) for backend integration
- [Health and provider status](http://127.0.0.1:8000/health) to see which engines are available

### 5. Enable faster hosted Whisper

The studio selects the Hugging Face Whisper API for new sessions. To enable it:

1. Open [Hugging Face token settings](https://huggingface.co/settings/tokens).
2. Create a fine-grained token with **Inference Providers** permission. A token
   that grants only repository read access may not be sufficient.
3. Set the token only in the server-side `.env` file:

```bash
HF_TOKEN=hf_your_token_here
HF_ASR_PROVIDER=hf-inference
```

The default hosted model is `openai/whisper-large-v3`; Large v3 Turbo is also
available. Medium and Small remain local choices because the configured hosted
provider does not currently serve them. Set `HF_WHISPER_MODEL` only to force
another compatible Hub model.

Hosted transcription sends recorded audio fragments to Hugging Face. The studio
labels this route and refuses it while **Privacy mode** is enabled. Local Whisper
remains available in the same menu and never needs a token. Its first request
downloads the selected model and may take several minutes.

Inference Providers includes limited monthly experimentation credits, not
unlimited free production usage. Review current usage and billing before a live
event.

### Full local model setup

The application works with Argos alone. For stronger local translation and
correction options, start any of these before selecting them in the studio:

```bash
# Self-hosted LibreTranslate on port 5000
./scripts/start_libretranslate.sh

# Hunyuan-MT MLX server on port 8081 (Apple Silicon)
./scripts/start_hunyuan_translation.sh

# Gemma through Ollama on port 11434
ollama pull gemma3:4b
ollama serve
```

NLLB downloads automatically on first use. Model weights, virtual environments,
runtime databases, audio, and benchmark media are excluded from Git.

## Reviewer Workflow

1. Open the moderator studio and create a lecture. Choose hosted Hugging Face
   Whisper or local Whisper, source and target languages, translation provider,
   and whether moderator review is required.
2. Start microphone capture or upload a test audio file. The browser must grant
   microphone permission for live capture.
3. Review the current segment at the top of the studio. Edit source or translation
   text before publishing when necessary. Saving a transcript edit reruns citation
   detection and translation.
4. To cite a quotation, select its words and choose **Mark as Quran** or
   **Mark as Hadith**. The backend searches the configured corpora and returns
   ranked suggestions. **Approve with best citations & publish** selects the
   highest-confidence non-overlapping references, while **Approve & publish**
   publishes without accepting suggestions.
5. Turn off moderator mode for automatic publication. Set the automatic citation
   threshold with the percentage slider; only matches at or above it are applied.
6. Every translation shows the engine that actually produced it. With **Auto**,
   the studio also reports the engine used for the latest result. Open any draft
   or published segment, choose another engine beside its translation, and press
   **Retranslate** to replace that language without changing the session default.
7. Open the audience display in a second browser or display. New translations
   appear at the top. Scrolling into older content pauses live-follow and exposes
   a **Latest** button with the number of unseen segments; no published history is
   removed from the page.
8. Choose **Download package** to export the full transcript, translations,
   accepted references, subtitles, metadata, and uploaded audio.

Lecture data is currently lost when the backend restarts. Download an export
before stopping a session that must be retained.

## Troubleshooting

- **A provider cannot be selected:** inspect `/health`. The studio prevents
  selection when credentials, a local service, or model dependencies are missing.
- **Auto used an unexpected engine:** read the provider badge beside the result.
  Auto tries available configured engines and falls back when one fails.
- **Microphone capture is unavailable:** use `http://127.0.0.1:8000`, grant browser
  permission, and press **Refresh inputs**. Browsers generally require a secure
  context or localhost for microphone access.
- **No Quran or Hadith suggestions appear:** run the reference import command and
  verify `REFERENCE_DB_PATH`, `QURAN_SQL_PATH`, and corpus paths in `.env`.
- **The first local transcription is slow:** the Whisper model may still be
  downloading or loading. Select a smaller local model for lower-memory machines.
- **Hosted Whisper cannot be selected:** create an `HF_TOKEN` with Inference
  Providers permission, restart the API, and inspect `huggingface_whisper` in
  `/health`.
- **Hosted transcription stops during a session:** the API reports permission,
  credit, rate-limit, payload-size, and timeout failures separately. Switch the
  session to Local Whisper to continue without the remote service.
- **Port 8000 is occupied:** start Uvicorn manually with another port, for example
  `PYTHONPATH=backend uvicorn app.main:app --reload --port 8010`.
- **A session disappeared after restart:** current lecture state is in memory.
  Export important sessions before stopping the backend.

## Translation Options

### Argos Translate

Argos is the smallest fully offline fallback. Install additional targets as
needed, for example:

```bash
source .venv/bin/activate
python scripts/install_argos_models.py ar en de fr tr
```

### LibreTranslate

LibreTranslate is self-hosted and does not need an API key. Start it separately:

```bash
./scripts/start_libretranslate.sh
```

Keep `LIBRETRANSLATE_URL=http://127.0.0.1:5000` in `.env`. The helper creates an
isolated environment and loads only Arabic and English by default. See the
[official installation guide](https://docs.libretranslate.com/guides/installation/).

### Hunyuan-MT on Apple Silicon

The best local translation result in the current benchmark came from the
4-bit MLX Hunyuan-MT service:

```bash
./scripts/start_hunyuan_translation.sh
```

The first run downloads `mlx-community/Hunyuan-MT-7B-4bit`. Keep the service on
port 8081 and choose **Hunyuan-MT** in the studio.

### Gemma with Ollama

Install [Ollama](https://ollama.com/download), then run:

```bash
ollama pull gemma3:4b
ollama serve
```

Set `GEMMA_MODEL` and `OLLAMA_BASE_URL` in `.env`. Gemma correction is shown as
an untrusted reviewer suggestion; raw Whisper text remains unchanged until a
reviewer explicitly uses and saves it.

### NLLB

Choose NLLB to download `facebook/nllb-200-distilled-600M` on first use. Public
models normally need no token. For gated/private Hub resources, create a suitable
token in [Hugging Face token settings](https://huggingface.co/settings/tokens)
and set `HF_TOKEN` in `.env`. Hosted ASR additionally requires Inference
Providers permission as described above.

## Optional API Credentials

All secrets belong in the server-side `.env` file. Never put them in frontend
JavaScript or commit `.env`.

| Provider | Environment variables | Where to obtain access |
| --- | --- | --- |
| Hugging Face Whisper API | `HF_TOKEN`, optional `HF_WHISPER_MODEL`, `HF_ASR_PROVIDER` | [Create a token](https://huggingface.co/settings/tokens) with Inference Providers permission; see the [ASR API guide](https://huggingface.co/docs/inference-providers/tasks/automatic-speech-recognition) |
| Quran Foundation search fallback | `QF_CLIENT_ID`, `QF_CLIENT_SECRET`, `QF_ENV`, `QF_AUTH_URL`, `QF_API_URL` | [Request API access](https://api-docs.quran.com/request-access/) and follow the [Content API quickstart](https://api-docs.quran.com/docs/quickstart/) |
| DeepL API Free | `DEEPL_API_KEY`, optional `DEEPL_API_URL` | [DeepL API plans and signup](https://www.deepl.com/pro-api) |
| Microsoft Translator | `MICROSOFT_TRANSLATOR_KEY`, `MICROSOFT_TRANSLATOR_REGION`, optional endpoint | [Create a Translator resource](https://learn.microsoft.com/azure/ai-services/translator/how-to/create-translator-resource) |
| Google Cloud Translation | `GOOGLE_TRANSLATE_API_KEY` | [Cloud Translation setup](https://cloud.google.com/translate/docs/setup) |
| Smartcat | `SMARTCAT_ACCOUNT_ID`, `SMARTCAT_API_KEY`, `SMARTCAT_PROFILE_ID` | [Smartcat API documentation](https://developers.smartcat.com/) |
| Hosted LibreTranslate | `LIBRETRANSLATE_URL`, optional `LIBRETRANSLATE_API_KEY` | [LibreTranslate documentation](https://docs.libretranslate.com/) |
| External Hadith search | `HADITH_SEARCH_API_URL` | Supply a backend endpoint matching the adapter contract; no stable public provider is bundled |

Cloud translation providers receive lecture text, and hosted ASR receives audio.
Enable **Privacy mode** to block hosted ASR, keep automatic translation routing
on local providers, and reject Smartcat. Other explicitly selected cloud
translation providers remain explicit and are labelled in the UI, so Privacy
mode is not a general network firewall.
Provider quotas, pricing, data processing terms, and credential restrictions are
the deployer's responsibility.

## Reference Data

The repository includes Tanzil Uthmani Quran text, the versioned QuranEnc Saheeh
English translation, and Pickthall English data as a fallback. Refresh the
verified English edition with:

```bash
python scripts/fetch_quranenc_translation.py
```

`scripts/fetch_reference_data.sh` downloads:

- [ceefour/sanad-hadith](https://github.com/ceefour/sanad-hadith), used only as a
  probable development retrieval source
- [ShathaTm/LK-Hadith-Corpus](https://github.com/ShathaTm/LK-Hadith-Corpus),
  whose Bukhari subset is manually checked while other collections are
  automatically segmented

Canonical reference translations take precedence over machine translation.
The reviewer has separate **Approve & publish** and **Approve with best
citations & publish** actions. The citation-aware action accepts the
highest-confidence non-overlapping matches, so alternative candidates for the
same words compete while distinct verses or Hadith spans are all preserved.
Only translations from verified corpus entries replace machine-translated
text. Quran matches prefer the bundled QuranEnc Saheeh English verse data and
expose its source and version to the reviewer. Locally, only the manually
checked Bukhari subset is considered a verified Hadith translation; other
Hadith collections remain review suggestions that require reviewer approval.

For broader manually checked Hadith coverage, request a free Sunnah.com API key
through the [official developer page](https://sunnah.com/developers). Until that
adapter is configured, do not treat automatically segmented Hadith translations
as authoritative.

Downloaded corpora, generated SQLite indexes, uploaded audio, model weights, and
benchmark media are intentionally excluded from Git. Review each corpus license
and attribution requirement before redistribution or commercial use. Reference
matching is assistive metadata, not a scholarly authentication ruling; a
qualified reviewer should verify citations and Hadith grading.

## Docker

```bash
cp .env.example .env
docker compose up --build
```

The compose file runs the application only, because the current code does not
use PostgreSQL, Redis, or Qdrant. Local `data/` is mounted into the container and
the Hugging Face cache is persisted. Services running on the host, such as
Ollama, LibreTranslate, and Hunyuan, are reached through
`host.docker.internal`.

## Tests and Benchmarks

```bash
make test
```

The API tests cover lecture lifecycle, translation routing, transcript context,
reference detection and approval, threshold configuration, audio retention, and
export contents.

For quality evaluation:

```bash
python scripts/fetch_benchmark_data.py
PYTHONPATH=backend python scripts/run_benchmarks.py \
  --model large-v3 \
  --providers local,nllb,gemma,auto
```

To benchmark the hosted ASR path using configured Hugging Face credits, add
`--asr-provider huggingface`. Reports record the ASR provider and model so local
and hosted latency can be compared without mixing runs.

See [evaluation methodology](docs/evaluation.md),
[translation model evaluation](docs/translation-model-evaluation.md), and
[resource and readiness notes](docs/resources-and-readiness.md). The latest
[codebase audit](docs/codebase-audit.md) records corrected issues, verification,
and remaining release blockers.

## Configuration

`.env.example` documents every supported setting. The most operationally
important values are:

| Variable | Default | Purpose |
| --- | --- | --- |
| `WHISPER_MODEL` | `large-v3` | Default ASR model |
| `WHISPER_DEVICE` | `cpu` | `cpu`, `cuda`, or another supported CTranslate2 device |
| `WHISPER_COMPUTE_TYPE` | `int8` | CTranslate2 precision |
| `HF_TOKEN` | empty | Server-side token with Inference Providers permission |
| `HF_WHISPER_MODEL` | empty | Optional compatible hosted model override |
| `HF_ASR_PROVIDER` | `hf-inference` | Hosted ASR provider routed through Hugging Face |
| `HF_ASR_TIMEOUT_SECONDS` | `120` | Hosted transcription timeout |
| `REFERENCE_DB_PATH` | `./data/references.sqlite` | Generated local corpus index |
| `AUDIO_STORAGE_DIR` | `./data/audio` | Original lecture audio fragments |
| `MAX_AUDIO_UPLOAD_BYTES` | `524288000` | Per-upload size limit (500 MB) |
| `CORS_ORIGINS` | localhost origins | Comma-separated allowed browser origins |

Automatic citation confidence is stored per lecture, configured in the studio,
and defaults to 0.80 rather than an environment variable.

## Repository Layout

```text
backend/             FastAPI app, local corpus matcher, providers, and tests
frontend-admin/      Reviewer and live-capture studio
frontend-audience/   Published audience display
datasets/            Small bundled sources and downloaded corpus locations
docs/                Architecture, evaluation, and readiness notes
scripts/             Model, corpus, and benchmark helpers
data/                Runtime index, audio, and exports (ignored)
models/              Local model weights (ignored)
```

## Production Checklist

Before an internet-facing release, add authenticated roles, durable database
storage, object storage and retention controls for audio, CSRF/rate-limit
protections, encrypted secret management, structured logs and monitoring,
background job workers, backup/restore procedures, and a deployment-specific
privacy policy. Run a supervised live benchmark on representative microphones,
accents, room acoustics, and network conditions, with domain experts reviewing
Quran/Hadith references.

No open-source license has been selected for this repository. Choose and add a
license, and confirm all dataset/model licenses, before publishing it as an
open-source project.
