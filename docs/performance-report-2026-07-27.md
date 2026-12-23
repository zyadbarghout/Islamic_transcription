# Latency, Citation, and Arabic Model Report — 2026-07-27

> Historical v1 report. The API and pages it describes have since been removed.

## Outcome

This pass adds measurable stage timing, prepares the selected ASR engine before
listening, removes duplicate citation work, makes Quran candidate retrieval
indexed, and integrates both Cohere Arabic ASR and Speechmatics.

The implementation is ready for manual microphone comparison. Speechmatics and
DeepL were exercised with server-side credentials from the ignored local
`.env`; no credential is present in source, tests, or benchmark reports. The
live results below are measurements from this machine and network, not vendor
claims.

## What changed

### Model lifecycle

- `POST /api/asr/warmup` prepares the chosen provider when a lecture is created
  or its ASR selection changes.
- Local Whisper and Cohere model instances remain loaded and are reused.
- Hosted Hugging Face and Speechmatics clients are also reused, preserving
  connection pools instead of recreating a client for every fragment.
- DeepL also reuses one HTTP client and connection pool across translations.
- The old start-listening warmup was removed. Starting the microphone no longer
  initiates model loading.

### Timing and cloud routing

- Every audio response exposes `Server-Timing` for `upload-store`, `context`,
  `transcription`, `correction`, `citation-detection`, `translation`,
  `broadcast`, and `total`.
- `X-ASR-Provider` records the provider actually used.
- `GET /api/performance` returns recent sample count, average, p50, and p95 by
  operation, provider, and stage.
- `auto` transcription follows `ASR_AUTO_PROVIDER_ORDER`, defaulting to
  Speechmatics, hosted Hugging Face, Cohere, then local Whisper. Privacy mode
  excludes both hosted providers.
- If a configured automatic provider fails during a request, the same audio
  fragment is retried with the next available provider; the response header and
  performance registry record the provider that actually succeeded.
- This is configuration-based routing, not a claim that one provider is always
  fastest. Use the runtime timings and representative audio to reorder it.
- Automatic general translation is quality-first: DeepL is first when its key
  is configured, followed by Microsoft, Google, LibreTranslate, and local
  engines. Exact Quran/Hadith references still use canonical local translations.
  Privacy mode never sends automatic translation to DeepL.

## Live provider benchmarks

The matched sample contains five Arabic clips totaling 66.49 seconds: Quran,
Hadith, a short lecture quotation, a longer Quran/commentary fragment, and a
non-reference commentary fragment. Every provider transcribed the same files.

| ASR | Mean clip latency | Median | Mean RTF | WER | CER | Citation recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Speechmatics enhanced | **1.67 s** | 1.69 s | **0.177** | **6.35%** | 3.42% | 100% |
| Cohere Arabic 2B (MPS) | 4.60 s | **1.99 s** | 0.433 | 8.38% | **3.54%** | 100% |
| Local Whisper `large-v3` | 8.43 s | 7.56 s | 0.749 | 13.17% | 7.41% | 100% |
| Hosted Hugging Face Whisper | 2.80 s | 2.51 s | 0.243 | 31.35% | 35.39% | 73.33% |

Speechmatics was fastest and most accurate on this sample, so it remains the
first automatic route. Cohere was the second-most accurate and stays entirely
local after its one-time 4.1 GB download. Its cached selection warm-up was
11.05 seconds; the first measured MPS inference also included compilation and
raised its five-item mean. Hosted Hugging Face was faster than local Whisper but
missed a very short Basmala completely. This small set is a regression and
provider-selection benchmark, not a production accuracy claim.

Translation used the same five gold texts and the five Cohere hypotheses.
Verified Quran/Hadith wording intentionally bypasses general translation.

| Provider | Gold mean latency | Gold BLEU | Gold chrF | End-to-end mean | End-to-end chrF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auto (DeepL when applicable) | **0.496 s** | **30.64** | **57.70** | 0.530 s | **54.64** |
| DeepL | 0.577 s | 28.85 | 56.91 | 0.564 s | 53.78 |
| Local Argos | 0.939 s | 17.13 | 41.73 | **0.405 s** | 42.72 |
| NLLB | 5.045 s | 25.18 | 48.18 | 3.060 s | 49.62 |
| Gemma 4B | 2.338 s | 24.58 | 53.18 | 1.579 s | 49.82 |

Automatic routing selected DeepL for every general item and
`canonical_local` for verified references. DeepL/Auto had the best overall
quality and strong latency; warm Argos remains the fastest private fallback for
the end-to-end sample. NLLB achieved a higher end-to-end BLEU than DeepL on
this tiny sample but was much slower and lower on chrF/token F1.

Ignored raw reports on this machine:

- `benchmarks/results/benchmark-2026-07-27-local.json`
- `benchmarks/results/benchmark-2026-07-27-speechmatics.json`
- `benchmarks/results/benchmark-2026-07-27-cohere.json`
- `benchmarks/results/benchmark-2026-07-27-huggingface.json`
- `benchmarks/results/benchmark-2026-07-27-translation-matrix.json`

### Citation detection and publication

- Segment translation consumes the citation results already computed for that
  segment instead of executing a second full detection pass.
- Quran text now has an FTS5 candidate index.
- Quran sliding windows are retrieved in one SQLite connection and independently
  ranked, then deduplicated and scored in memory. This preserves multi-quotation
  diversity without repeatedly opening the database.
- An explicit Hadith trigger skips Quran retrieval, and manual Quran/Hadith
  marking searches only the requested corpus.
- Hadith retrieval no longer performs a leading-wildcard scan across roughly
  95,000 records before its FTS query.
- Publishing accepted citations reuses an already canonicalized translation
  when every selected canonical translation is already present. It retranslates
  if any selected citation is missing, preserving the multi-citation behavior.
- Partial Quran quotations are aligned to their spoken Arabic token span. A
  general translator supplies only an alignment signal; published wording is a
  contiguous excerpt copied from the verified corpus translation, never newly
  generated Quran translation.
- Full verses still use the full verified translation. QuranEnc footnote markers
  are removed without removing meaningful bracketed wording.
- Unspoken Basmala prefixes are excluded from the coverage calculation.
- No-trigger short quotations use coverage relative to the shorter text, which
  restores recall for fragments of long verses.
- Tied low-confidence repetitions of the same formula across three or more
  verses are suppressed when there is no explicit Quran cue. This fixes the
  negative `فاتقوا الله عباد الله` family without suppressing exact recitation.
- Hadith candidates must overlap meaningful matn words, not merely an intro or
  honorific such as `قال رسول الله صلى الله عليه وسلم`.
- Detection runs in the thread pool, so a difficult reference lookup no longer
  blocks the FastAPI event loop.

## Local citation measurements

Measurements used the existing 6,236-ayah / 95,166-Hadith local database on the
same machine. Baseline values are the two consecutive measurements captured
before implementation; after values are the median of ten runs. They are
directional development measurements, not a production load test.

| Input | Before | After p50 | Directional reduction |
| --- | ---: | ---: | ---: |
| Short Quran quotation | 50.4 ms average | 10.5 ms | 79% |
| Short Hadith quotation | 466.1 ms average | 29.5 ms | 94% |
| Long Quran/commentary fragment | 529.5 ms average | 131.2 ms | 75% |
| Three Quran quotations in commentary | not recorded | 215.1 ms | quality regression test passes |

The whole segment saves more than this table suggests because the previous
translation path repeated citation retrieval. The new test asserts exactly one
full detection pass per segment.

## Recall-first citation retrieval

The citation benchmark now treats positive-reference recall and negative-text
false positives as separate objectives. That prevents a correct rejection from
masking a missed Quran or Hadith quotation in one averaged number.

Research reviewed before this pass supports a staged hybrid design. The
IslamicEval 2025 system combines normalized inverted retrieval, character
3-grams, word n-gram overlap, phrase continuity, substring matching, and a
bounded reranker. SQLite documents FTS5/BM25 as an indexed candidate retriever
and its trigram tokenizer as a substring-retrieval option. A recent Quranic
passage-retrieval study likewise uses hybrid candidates, reranking, and explicit
zero-answer gating. Sources:

- <https://aclanthology.org/2025.arabicnlp-sharedtasks.70.pdf>
- <https://www.sqlite.org/fts5.html>
- <https://arxiv.org/abs/2606.13837>

The implementation uses the lowest-latency parts needed for quotation recovery:

- normalized exact and BM25 word retrieval;
- independently ranked sliding-window queries in one SQLite connection, so a
  dominant quotation cannot consume the candidate budget for later quotations;
- in-memory token overlap and character-level RapidFuzz partial alignment for
  ASR spelling changes and excerpts from very long Hadith records;
- a wider recall candidate threshold that retains uncertain matches as
  `probable` instead of treating them as verified;
- the existing 80% automatic-publication threshold remains a separate decision
  gate, and an exact standalone-greeting guard prevents a common phrase from
  becoming a Hadith suggestion.

For Quran publication, Quran Foundation's guidance is the stricter constraint:
vetted translations should not be retranslated or casually modified. The
Quranic Arabic Corpus and Quran Foundation APIs also expose word-level text and
translations, which validates word/span alignment as the right direction. The
local corpus currently has verified English verse translations but not a full
word-by-word alignment table, so this implementation finds a contiguous span
inside the verified verse translation and uses machine translation only as a
private locator. Sources:

- <https://api-docs.quran.foundation/docs/tutorials/faq/>
- <https://api-docs.quran.foundation/docs/sdk/javascript/verses/>
- <https://corpus.quran.com/documentation/>

Measured against the version-4 benchmark manifest:

| Input | Positive reference recall | All reference groups hit | Negative false positives | Detection latency |
| --- | ---: | ---: | ---: | ---: |
| 20 gold transcripts | **100% (16/16 positive items)** | **100%** | **0/4** | 385 ms mean, 819 ms p95 |
| 5 local Whisper hypotheses | **100%** | **100%** | 0/1 | provider report |
| 5 Speechmatics hypotheses | **100%** | **100%** | 0/1 | provider report |
| 5 Cohere hypotheses | **100%** | **100%** | 0/1 | provider report |
| 5 hosted HF hypotheses | 73.33% | 60% | 0/1 | provider report |

The recall-first target is met on the current 16-positive manifest while all
four negative controls are now clean. This is not a mathematical guarantee of
100% recall on arbitrary future audio; keep expanding the manifest with real
moderator misses and preserve this gate before tuning precision further.

Reproduce this gate with:

```bash
PYTHONPATH=backend python scripts/benchmark_citation_recall.py \
  --asr-report benchmarks/results/benchmark-2026-07-27-local.json \
  --asr-report benchmarks/results/benchmark-2026-07-27-speechmatics.json \
  --asr-report benchmarks/results/benchmark-2026-07-27-cohere.json \
  --asr-report benchmarks/results/benchmark-2026-07-27-huggingface.json \
  --output benchmarks/results/citation-recall-latest.json
```

## Provider implementation notes

### Cohere Arabic

- Model: `CohereLabs/cohere-transcribe-arabic-07-2026`.
- Runtime: local Transformers 5.4+, Torch, and the authenticated Hugging Face
  model cache.
- The 2B model is loaded once and reused.
- Browser WebM/Ogg fragments are normalized with FFmpeg to mono 16 kHz PCM WAV
  before Transformers loads them. This avoids requiring TorchCodec merely to
  decode a browser container and matches the Speechmatics upload preparation.
- The provider returns one timed segment covering the captured audio fragment
  because the model does not provide word timestamps.
- The browser's VAD remains important: the model card warns that silence can
  produce hallucinations and says the model has no built-in timestamps or
  speaker diarization.
- Primary resource:
  <https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026>

### Speechmatics

- Mode implemented: synchronous Cloud Batch API for each existing pause-delimited
  browser fragment.
- The result retains word-derived start/end times and confidence.
- The default is `enhanced` Arabic with a reusable Islamic custom vocabulary.
  Set `SPEECHMATICS_MODEL=standard` when the benchmark shows its faster
  turnaround is worth the accuracy tradeoff.
- Arabic-English code switching can be tested with
  `SPEECHMATICS_LANGUAGE=ar_en`.
- Synchronous API:
  <https://docs.speechmatics.com/speech-to-text/batch/synchronous>
- Models and speed/accuracy tradeoff:
  <https://docs.speechmatics.com/speech-to-text/models>
- Arabic and Arabic-English language packs:
  <https://docs.speechmatics.com/speech-to-text/languages>
- Custom dictionary:
  <https://docs.speechmatics.com/speech-to-text/features/custom-dictionary>

### DeepL

- General Arabic translation uses the JSON `POST /v2/translate` API with the
  credential in the authorization header.
- One reusable `httpx.Client` preserves its connection pool across segments.
- DeepL is the first non-private automatic translation route, but canonical
  Quran/Hadith output and Privacy mode remain local.
- Translate API reference:
  <https://developers.deepl.com/api-reference/translate/request-translation>

## Remaining latency opportunities

1. **Speechmatics Realtime:** the current browser records until a pause, uploads
   the fragment, then starts ASR. Speechmatics Realtime can emit partials in
   under 500 ms and finals at roughly 0.7–2 seconds. A follow-up should stream
   PCM over one lecture-long WebSocket instead of submitting batch jobs after
   each pause. That is a protocol/UI change, not a safe drop-in for this pass.
   See <https://docs.speechmatics.com/speech-to-text/realtime/output>.
2. **Capture delay:** the default 0.8-second pause is intentional segmentation
   latency. Tune it separately from backend latency; lowering it can cut
   perceived delay but increases fragment count and may reduce ASR context.
3. **Correction:** Gemma correction is sequential and can dominate turnaround.
   It remains off by default. Consider asynchronous moderator suggestions rather
   than placing it on the publication critical path.
4. **Multi-language translation:** target languages are translated sequentially.
   Independent cloud target requests can run concurrently with bounded
   concurrency.
5. **Model memory:** switching between large local models evicts the currently
   selected model rather than retaining multiple multi-gigabyte copies. This is
   deliberate; preloading occurs on selection so the cost is paid before audio
   starts.
6. **Production telemetry:** the in-memory performance registry resets on API
   restart. Export these measurements to a durable metrics backend before a
   production pilot.
7. **Citation p95:** gold citation detection is 385 ms mean / 819 ms p95. The
   next safe optimization is caching normalized FTS candidates and Hadith matn
   token sets; it should be evaluated against the same recall gate.
8. **Verified languages:** the bundled QuranEnc corpus is English-only. Partial
   verified excerpts therefore work for English today. Other target languages
   fall back to labelled general translation rather than pretending generated
   wording is a verified citation. Importing vetted target-language corpora or
   Quran Foundation word translations is the next coverage step.

## Reproduction and manual test plan

Install the updated runtime, accept Cohere model access, and configure cloud
keys without putting them in source control:

```bash
uv sync --group legacy
.venv/bin/hf auth login
```

The Cohere run also needs `transformers>=5.4`, in an environment of its own.

Set `SPEECHMATICS_API_KEY` and `DEEPL_API_KEY` only in `.env`, then fetch the
existing benchmark media:

```bash
python scripts/fetch_benchmark_data.py
```

Run every ASR provider against the same item set:

```bash
PYTHONPATH=backend python scripts/run_benchmarks.py \
  --asr-provider local --model large-v3-turbo --providers '' \
  --output benchmarks/results/asr-local-turbo.json

PYTHONPATH=backend python scripts/run_benchmarks.py \
  --asr-provider huggingface --model large-v3-turbo --providers '' \
  --output benchmarks/results/asr-huggingface-turbo.json

PYTHONPATH=backend python scripts/run_benchmarks.py \
  --asr-provider cohere --providers '' \
  --output benchmarks/results/asr-cohere-arabic.json

PYTHONPATH=backend python scripts/run_benchmarks.py \
  --asr-provider speechmatics --providers '' \
  --output benchmarks/results/asr-speechmatics.json
```

Compare normalized WER, CER, ASR latency, and real-time factor. Then perform one
live microphone session per provider with at least 20 representative fragments. The production choice should be based on
p50/p95 total latency and reviewed Quran/Hadith accuracy, not average ASR time
alone.

## Verification

- 86 backend tests pass.
- Tests cover Cohere single-load reuse, Cohere fragment timing, Speechmatics
  request configuration/client reuse/word timing, DeepL connection reuse and
  completed-job transcript retrieval, automatic ASR failure fallback, DeepL
  connection reuse and auto precedence, missing credentials, model warmup before
  listening, one citation pass per segment, diversified Quran candidate lookup,
  multi-quotation and long-Hadith recall regressions, timing headers, aggregate
  runtime metrics, and benchmark latency summaries.
- Existing Quran/Hadith accuracy, multi-verse, negative-control, translation,
  review, export, and API tests remain green.
- Python modules/scripts compile and the admin JavaScript passes syntax checks.
