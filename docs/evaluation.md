# Evaluation-Driven Project Definition

## Day-to-day testing workflow

You never need to feed a live khutbah to check a change. Pick the cheapest
check that can catch what you touched:

| Command | Time | Needs models | Catches |
| --- | ---: | :---: | --- |
| `make test` | ~1 min | no | logic regressions in v2 |
| `make check` | ~3 min | no | the above + TypeScript + browser e2e of the studio |
| `make eval-quick` | ~2 min | yes | one real 5-minute sermon at 3x through the production default (Verified): lost or duplicated captions, stalls, WER, holds |
| `make eval` | ~20 min | yes | the full 60-minute development split with human transcripts, production default |
| `make caption-report R=…` | seconds | no | for any report: WER, caption length, and how wrong held vs published captions are |
| `make eval-fast` | ~17 min | yes | the same split in Fast mode (Nemotron only) |
| `make eval-live` | ~16 min | yes + DeepL | three sermons at real time through the full default pipeline: what the audience waits for, including behind held captions |
| `make eval-translation` | ~10 min | yes + DeepL | whether caption errors come from ASR or from translation |
| `make eval-translators` | ~10 min | yes + DeepL | blind side-by-side of translators on 30 real captions |

Run `make eval-quick` after any change to ASR, boundaries, handoff or the
caption pipeline: unit tests use fake decoders and cannot see real-audio
failures (an odd-byte handoff once silenced Nemotron for 90 seconds while
every unit test passed). Run `make eval` before merging such changes and
compare `WER`, `valid` and the per-caption `review_reasons` with the previous
report in `benchmarks/results/sermon-v1/`.

`make eval-translation` reads the latest `make eval` report, translates each
caption twice with the production local translator — once from the human
reference Arabic and once from the ASR Arabic — and scores both against a
DeepL translation of the reference. `mt_only` measures the translator,
`asr_loss` measures what ASR errors cost the audience. It writes the worst
captions to a Markdown file for a human to read.

### The default, and why

There is one default, set in code (`backend/app/live_models.py`) and mirrored
by the studio. Every other choice lives under Advanced and is per session.

| Setting | Default | Evidence |
| --- | --- | --- |
| Transcription | Verified: Nemotron live words, each caption checked by Cohere | dev split 7.5% WER vs 14.3% Fast; held-out 5.4% |
| Caption delivery | derived: Verified waits for its check, Fast shows at once | whole-sentence captions, no live preview |
| Translation | Automatic: DeepL with previous-caption context when `DEEPL_API_KEY` is set, otherwise local Hy-MT; falls back to Hy-MT for 60 s if DeepL fails | blind review: 3/30 major errors vs 6/30 (Hy-MT 7B) and 18/30 (1.8B) |
| Caption length | ~7 s target; a complete clause followed by a real breath may close from 6 words | median 12.0 s -> 9.9 s on the held-out split |

The checkpoint-verification mode (`COHERE_CHECKPOINT_VERIFICATION`) and
the delivery/engine environment overrides were removed: they were worse on
every measured axis or let `.env` silently disagree with the studio.

### Verified-mode accuracy, 2026-10-18

Production default, accelerated pace (which overloads Cohere a little, so a
few more captions time out than at real time):

| Change (cumulative) | dev WER | held-out WER | captions held |
| --- | ---: | ---: | ---: |
| Per-caption Cohere check (start of day) | 9.8% | 6.9% | 19% (dev) / 18% (held-out) |
| + re-attach detached و/ف prefixes from Cohere | 9.3% | | 28%* |
| + drop Cohere words outside the caption's own edges, reject Latin-script output, shorter captions | 7.6% | | 23% |
| + Arabic punctuation no longer counts as a different word | 7.5% | 5.4% | 21% (dev) / 4% (held-out) |

\* run-to-run noise in the hold count at accelerated pace is large.

The biggest single gain came from edge trimming. Cohere hears a little audio
overlap on each side of a caption and often returned the neighbouring
caption's first or last words, so those words were shown twice (insertions
fell from 217 to 110 on the dev split). Held captions are genuinely worse:
held for engine disagreement 25% WER vs 4.7% for published captions
(`make caption-report`), so holding them remains the safe choice.

Speed: DeepL no longer shares the single local GPU lease with Cohere (Cohere
queue wait fell from ~0.4 s, worst 3.7 s, to 0), and with DeepL each caption
is translated while Cohere is still checking it. The result is reused when
Cohere confirms the words (about half of captions).

### Reading a report: on-air WER and coverage

Overall WER also scores the live text of held captions, which the audience
never sees. Which captions get held varies between runs, so overall WER is
noisy: three identical runs of one sermon gave 5.0%, 6.2% and 8.6%. The
audience-facing numbers are stable (`make caption-report`):

- **on-air WER**: errors in published captions only (4.7-4.9% on the same
  three runs);
- **coverage**: share of transcribed words that reached the audience.

A change is better when it lowers on-air WER without lowering coverage, or
raises coverage at the same on-air WER. Compare whole splits, not single
sermons: per-sermon noise is a few points.

| Run | on-air WER | coverage | median caption |
| --- | ---: | ---: | ---: |
| held-out, before 2026-10-18 changes | 5.7% | 85% | 12.0 s |
| held-out, now | 4.6% | 97% | 9.9 s |
| dev, before the 5 s hold and clause openers (accelerated) | 4.5% | 82% | 9.2 s |
| dev, now (accelerated) | 4.9% | 86% | 9.3 s |
| 3 hard dev sermons, real time with DeepL | 6.7% | 75% | 8.6 s |

Hard sermons lose coverage because both engines are genuinely wrong there:
on held captions Cohere's own text is 20-50% wrong, so publishing it instead
would put wrong meaning on screen. A WhisperKit tie-breaker was tried and
rejected (released captions still 17-24% wrong, +5 s per caption).

### Production checks, 2026-10-18

- Real time, full pipeline with DeepL (`make eval-live`): last word to screen
  p50 5.2 s, p90 9.2 s; captions behind a held one waited 9.3 s with the old
  15 s hold, now capped at 5 s. No stalls or audio loss.
- Soak: all 12 dev sermons back to back (72 min) at real time through the
  full pipeline with the local translator. Zero incidents or stalls, 99.99%
  audio coverage, nothing dropped; last word to screen p50 6.5-7.3 s in
  every 12-minute block (DeepL is ~1.5 s faster); memory of Nemotron,
  Cohere and the pipeline flat, llama-server levels off at ~300 MB.
- Chaos: Cohere killed 60 s into a real-time session. The moderator saw the
  offline alert after 6 s, captions continued at Fast quality, Cohere was
  restarted automatically and Verified resumed after ~22 s. Nothing held or
  lost.

### Where captions are cut and how late speech is heard, 2026-12-23

Simulated on a PC without the speech engines, so run `make eval-quick` and
`make eval-live` before relying on it. Punctuated Arabic was fed word by word
to the cutting rule with the punctuation hidden; a cut counts as wrong when no
full stop or comma stood there. Pauses were random: most phrase ends, few
gaps inside a phrase.

| Texts | Pauses | Wrong cuts before -> after | Last word to cut, p50 |
|---|---|---|---|
| 100 held-out hadith texts | heard | 49.5% -> 14.0% | 3.7 s -> 2.3 s |
| 100 held-out hadith texts | none | 37.7% -> 23.7% | 3.9 s -> 2.2 s |
| 14 sermon-style paragraphs, 537 words | heard | 31.5% -> 3.5% | 3.7 s -> 2.3 s |
| 14 sermon-style paragraphs, 537 words | none | 30.3% -> 6.7% | 4.0 s -> 2.2 s |

The sermon-style text was written for this test and also used to choose
settings; real sermon transcripts are still missing. Many of the remaining
hadith errors are cuts before "he said", where the source has no comma.
`scripts/train_phrase_ends.py` rebuilds the learned scores and prints their
quality on held-out texts (AUC 0.95 with one following word).

Voice, with the real scheduler on a simulated clock (German, median from
caption to its first spoken word): 3.4 s -> 1.6 s with the Mac's speed. An
engine that returns whole clips at 0.9 s per second of speech: 12.0 s ->
10.7 s; one that streams at 0.45: 1.8 s.

### Final evaluation, 2026-10-19 (commit 9b247b7b)

Production default (Verified, DeepL agreement check via `--translation
agreement`), accelerated pace, nothing else running. 58 windows, 57 valid
(one extra-split sermon had a Nemotron stall).

| Suite | Audio | on-air WER | coverage | median caption |
| --- | ---: | ---: | ---: | ---: |
| SAT dev (12) | 60 min | 5.8% | 90% | 9.2 s |
| SAT held-out (6) | 30 min | 6.0% | 97% | 9.6 s |
| SAT extra (32, never tuned on) | 160 min | 6.8% | 91% | 9.2 s |
| Mecca khutbahs, natural audio (8) | 167 min | 7.2% | 83% | 10.4 s |

Compared with yesterday's code run on the same day and machine (held-out):
on-air WER 5.0% -> 6.0% at the same coverage, almost entirely extra
deletions: Cohere's shorter text published under "content doubt", and words
lost at caption starts. The opening-rule change is a net win (Mecca 177 ->
64 errors in the captions it affects, dev 27 -> 8, extra 78 -> 54; held-out
4 -> 6). Coverage rose on every suite (dev 86% -> 90%, Mecca 78% -> 83%).

### Translator comparison, 2026-10-18

Blind review of 30 dev-split captions (12 sermons), translated from the ASR
Arabic, scored 0-3 for meaning against what the speaker said:

| Translator | EN mean | EN major/wrong | DE mean | DE major/wrong | p50 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepL + previous-caption context | 2.50 | 3/30 | 2.47 | 4/30 | 0.54 s |
| Hy-MT2-7B Q4_K_M + context + glossary | 2.20 | 6/30 | 2.13 | 5/30 | 3.2 s |
| DeepL without context | 2.10 | 6/30 | 1.97 | 10/30 | 0.54 s |
| Hy-MT2-1.8B Q4_K_M + context + glossary | 1.47 | 18/30 | 1.17 | 19/30 | 0.9 s |

Two of the worst errors came from ASR, not translation, and every translator
reproduced them: "وارض اللهم" heard as "وضل اللهم" (a prayer for the caliphs
became "may Allah turn away from them") and "إن الله ليحمي" heard as "لا يحمي"
(a negation flip in a hadith).

### Spoken translation TTS, phase 0, 2026-11-01

Qwen3-TTS 0.6B Base (MLX) on the M1 Pro, with Nemotron and Hy-MT resident.
Six khutbah-style captions each in English and German (`scripts/bench_tts.py`):

| Weights | s per audio s | First audio | Peak memory |
| --- | ---: | ---: | ---: |
| bf16 (download) | 0.76 | 0.28 s | 2.0 GB |
| 8-bit (quantized locally) | 0.57 | 0.21 s | 2.0 GB |
| **6-bit (quantized locally)** | 0.54, **0.60 with cloning** | 0.22 s | **1.3 GB** |
| 4-bit (quantized locally) | 0.50 | 0.20 s | 1.2 GB |

Budget for both languages: on the dev and held-out runs the imam speaks 1.28
Arabic words per second of sermon time. At about 1.4 English and 1.5 German
words per Arabic word, and the voice's measured 2.97 / 2.55 words per second,
each sermon second needs 0.60 s of English plus 0.75 s of German speech. At
0.60 s per audio second, synthesis is busy about 81% of sermon time (70% at
the scheduler's 1.15x tempo). bf16 would need 103%. **Default: 6-bit**
(keeps up, smallest memory next to Cohere). 4-bit is kept in reserve if the
live soak shows contention with Cohere. Not yet measured: running alongside
Cohere's decodes, and German/English quality, which the user judges by ear.

The Base model has no built-in speaker. Unconditioned, its timbre changed
per caption (median pitch 90-209 Hz over six captions). Cloned from a fixed
synthetic reference (`assets/tts/neutral-voice.flac`, made by the model, no
real person), it held 96-117 Hz over twelve captions. That reference is the
neutral voice.

## Mecca sermon suite

The `sat-mecca-sermons-v1` suite exercises the same streaming ASR, semantic
assembly, and local Quran/Hadith pipeline used by a live session. It contains a
fixed 60-minute development split and a separately locked 30-minute held-out
split from the CC BY 4.0 SAT corpus.

```bash
.venv/bin/python scripts/fetch_sermon_evaluation.py --split dev
.venv/bin/python scripts/run_sermon_evaluation.py \
  --split dev --mode nemotron --pace accelerated
```

Use `--pace realtime --ids sat_sermon_1_dev` for a five-minute real-time
transport and latency rehearsal. Verified mode is selected with
`--mode adaptive`. The held-out split requires an explicit unlock:

```bash
.venv/bin/python scripts/fetch_sermon_evaluation.py --split test
.venv/bin/python scripts/run_sermon_evaluation.py \
  --split test --mode nemotron --pace accelerated --unlock-test
```

Reports are written to `benchmarks/results/sermon-v1/` as JSON and a local HTML
review page with audio, reference text, pipeline text, and semantic units.
Audio remains in the ignored `benchmarks/data/` directory and is never written
to the production session database.

### Consistent ASR workflow

The sermon runner now records accepted, committed, and dropped PCM bytes. A run
with an audio gap, a pipeline incident, less than 99.9% committed coverage, or
dropped audio is marked invalid and excluded from aggregate WER. Diagnostic
truncation through `--max-audio-seconds` is also marked non-comparable. This
prevents a queue overflow or incomplete capture from being misreported as a
model-quality failure.

Compare the 560 ms and 1120 ms Core ML builds without disturbing the running
venue service:

```bash
python scripts/run_nemotron_chunk_sweep.py \
  --split dev --chunks 560 1120 --pace realtime
```

The sweep starts each model on its own temporary local port and selects by p90
window WER, aggregate WER, then latency. The model download may make the first
run slow. Do not unlock the held-out split while selecting a chunk size.

In Verified mode, Nemotron supplies real selected-token posterior statistics,
audio coverage, and transcript revision rate. The versioned selector invokes
Cohere only for risky units. Missing posterior data fails safe and invokes the
specialist. To collect an unbiased paired development run and calibrate the
selector:

```bash
python scripts/run_sermon_evaluation.py \
  --split dev --mode adaptive --verify-all --pace realtime \
  --output benchmarks/results/sermon-v1/dev-paired.json
python scripts/calibrate_asr_selector.py \
  benchmarks/results/sermon-v1/dev-paired.json
```

The automatic specialist budget is two seconds. A miss keeps valid Nemotron
text and does not block publication. Candidate selection explicitly protects
negations and numbers and favors the candidate with stronger sacred-text
alignment. Material disagreement remains reviewable.

### Optional CUDA domain adaptation

Fine-tuning is conditional: run it only if the complete valid development suite
still misses the accuracy target after chunk and selector calibration. The SAT
training builder excludes every sermon used by either evaluation split before
downloading clips, then splits remaining data by sermon to avoid speaker
leakage.

```bash
python scripts/check_cuda_asr_cluster.py --require-ready
python scripts/build_sat_training_manifest.py \
  --output-root /cluster/data/bayan-sat

export NEMO_ROOT=/cluster/src/NeMo
export NEMOTRON_NEMO=/cluster/models/nemotron-3.5-asr-streaming-0.6b.nemo
export ASR_TRAINING_ROOT=/cluster/data/bayan-sat
export ASR_FINETUNE_OUTPUT_ROOT=/cluster/runs/bayan-nemotron
scripts/run_nemotron_finetune.sh
```

The training launcher refuses manifests without a zero-overlap audit. Its thin
NeMo wrapper restores the prompt-conditioned checkpoint and copies that
checkpoint's language-prompt dataset configuration instead of replacing its
tokenizer or architecture with a generic ASR config. It uses one CUDA GPU,
BF16, and a low `1e-5` learning rate. Copy the resulting `.nemo` checkpoint to
the Mobius conversion environment and convert a 1120 ms Core ML candidate:

```bash
export MOBIUS_ROOT=/cluster/src/mobius
export NEMOTRON_NEMO=/cluster/runs/bayan-nemotron/model.nemo
export NEMOTRON_COREML_OUTPUT=/cluster/models/bayan-1120ms
scripts/convert_nemotron_coreml.sh
```

Evaluate the converted artifact locally before enabling it:

```bash
python scripts/run_nemotron_chunk_sweep.py \
  --split dev --chunks 1120 --pace realtime \
  --output-root benchmarks/results/sermon-v1/baseline-1120
python scripts/run_nemotron_chunk_sweep.py \
  --split dev --chunks 1120 --model-path /path/to/bayan-1120ms --pace realtime \
  --output-root benchmarks/results/sermon-v1/candidate-1120
python scripts/compare_asr_reports.py \
  benchmarks/results/sermon-v1/baseline-1120/dev-1120ms.json \
  benchmarks/results/sermon-v1/candidate-1120/dev-1120ms.json
```

Only after the development gate passes should the held-out split be run once.
An under-15% target is an acceptance criterion, not a value the code can claim
before those full, valid runs complete.

SAT removed detected pauses and kept 200 ms at either edge of each phrase. The
fetcher inserts a documented 450 ms silent separator when reconstructing each
window, giving the production VAD an approximately 850 ms endpoint candidate.
Spoken PCM is not changed. Reports distinguish the fixed 90 minutes of speech
from the longer reconstructed playback duration.

SAT provides human transcripts aligned to short audio phrases. Those cuts are
not semantic-boundary ground truth. Boundary precision/recall remains unset
until a reviewer adds word-offset annotations to
`benchmarks/sermon-v1/boundaries.jsonl`. Quran/Hadith scores are labelled
`gold_derived_from_reference_transcript`: candidates derive from the human
transcript but still need a second human reference audit.

## Revised aim

Build a moderator-first system that transcribes Arabic Islamic lectures, translates
them for a live audience, and identifies Quran and Hadith quotations without
silently replacing uncertain speech with invented or incorrectly sourced sacred
text.

The system must preserve three distinct records:

1. Immutable raw ASR output.
2. Optional LLM correction suggestion with model provenance.
3. Moderator-approved transcript and translation.

## Requirements

### Transcription

- Stream or upload Arabic lecture audio with timestamps.
- Preserve the raw Whisper output.
- Pass only the previous two Arabic segments to Whisper as continuation context.
- Give an LLM corrector the full Islamic-lecture instruction and previous two
  segments, but treat its result as an untrusted suggestion.
- Report normalized WER, CER, latency, and real-time factor by audio domain.

### Quran and Hadith

- Match normalized, partially quoted, and small-ASR-error variants.
- Return collection, number or ayah key, canonical Arabic, source, confidence,
  and verification status.
- Use canonical translations only for verified matches.
- Require moderator review for probable matches.
- Never automatically publish a replacement solely because an LLM says that a
  passage is Quran or Hadith.

### Translation

- Evaluate translation on gold Arabic independently of ASR.
- Evaluate translation on ASR output to expose compounded error.
- Prefer verified local Quran/Hadith translations over generic machine
  translation.
- Keep provider provenance and allow moderator editing.
- Use NLLB before Gemma in local automatic routing based on the current
  end-to-end benchmark.

### Evaluation

- Version every manifest and preserve source/licensing metadata.
- Keep research-only media out of version control.
- Measure ASR, translation, reference retrieval, and latency separately.
- Do not use automatic metrics as a substitute for theological or translation
  review.
- Prevent benchmark material from entering future training data.

## Benchmark v3

The manifest contains 20 clips and 351.05 seconds of audio:

- Six lecture segments containing explicitly introduced Hadith quotations.
- Four lecture segments containing Quran quotations, including multi-verse
  passages.
- Four lecture commentary negative controls containing no Quran or Hadith
  quotation.
- Three exact Quran recitation clips and three exact Hadith Jibril clips.

No public corpus was found that combines authentic Arabic lecture audio, Arabic
transcripts, English translations, and span-level Quran/Hadith labels in one
license-clear package. The benchmark therefore uses a layered corpus:

- The lecture excerpt is from *Good Character Returns Back To Four Ahadith*.
  Its media is research-only because no redistribution license was identified.
- Quran clips are selected from
  `Salama1429/tarteel-ai-everyayah-Quran`.
- Hadith clips are selected from
  `siddiqiya/ar-quran-hadith14books-MSA`.
- Two Friday-sermon clips come from the CC BY 4.0 Sermon Audio and Text
  dataset. Its English references were authored for this evaluation and are
  silver, pending human review.
- Eight clips come from four Islamweb lectures whose publisher transcripts
  explicitly mark Quran and Hadith spans. Their terms permit local personal
  research use but not public redistribution without written permission.
- Hadith retrieval uses Sanad Hadith plus the LK Hadith Corpus. LK Bukhari matn
  segmentation is the manually checked subset; the other LK collections use
  automatic segmentation and remain `probable`.
- Quran Arabic uses Tanzil Uthmani text. English canonical lookup uses the
  Pickthall edition distributed by `fawazahmed0/quran-api`.

See `benchmarks/manifest.json` for item-level URLs, labels, accepted citations,
and redistribution status.

## Results

These are macro averages over only 20 clips and must not be presented as
production accuracy.

| Layer | Result |
| --- | ---: |
| Audio duration | 5m 51s |
| Whisper `large-v3` normalized WER | 21.96% |
| Whisper normalized CER | 10.67% |
| Reference kind recall on gold transcripts | 100% |
| Reference kind precision on gold transcripts | 100% |
| Exact citation recall on gold transcripts | 100% |
| Reference kind recall on raw ASR | 100% |
| Reference kind precision on raw ASR | 100% |
| Per-reference recall on raw ASR | 98.33% |
| All expected references found per raw-ASR clip | 95% |
| False positives on four negative controls | 0% |
| Annotation-label precision on raw ASR | 68.96% |
| Gemma suggestion WER | 26.00% |
| NLLB gold-text BLEU / chrF++ | 20.96 / 44.13 |
| NLLB end-to-end BLEU / chrF++ | 17.29 / 40.05 |
| Hunyuan-MT gold-text BLEU / chrF++ | 24.27 / 51.66 |
| Hunyuan-MT end-to-end BLEU / chrF++ | 18.73 / 46.80 |

The original ASR configuration scored about 70% WER because an English
correction instruction was passed to Whisper as `initial_prompt`. Whisper treats
that field as prior transcript text. Separating Whisper history from LLM
instructions fixed that defect, but the larger and more realistic benchmark
shows major speaker and recording variation: individual clip WER reaches
63.8% and 83.8%.

Gemma initially increased WER to 63.05% by completing a Hadith, repeating text,
and copying previous context. A stricter prompt now receives the complete
Islamic-lecture instruction and the previous two segments. Across all 20 clips,
however, it still increases WER from 21.96% to 26.00% and reduces citation
recall on the new clips. Gemma is therefore exposed only as an untrusted
moderator suggestion.

Annotation-label precision is intentionally strict. Parallel Hadith narrations
or alternate database editions count as unconfirmed unless they are aliases in
the manifest. A low value does not prove every additional result is wrong, but
it shows that returning up to eight similarly scored Hadith records is too
ambiguous for automatic publication.

Hunyuan-MT replaces NLLB as the recommended local translator. It substantially
reduces truncation and improves both metric layers, but it is not safe for
unattended sacred-text translation. In a difficult Bukhari revelation excerpt,
it still confuses who performs an action and adds an explanatory parenthetical.
Canonical database translations are therefore used only when a complete source
span aligns strongly; partial quotations stay model-translated and reviewable.
Gold-text scoring remains stronger than end-to-end scoring, confirming that ASR
error compounds translation error.

## Reproduce

```bash
source .venv/bin/activate
python scripts/fetch_benchmark_data.py
PYTHONPATH=backend python scripts/run_benchmarks.py \
  --model large-v3 \
  --providers nllb \
  --output benchmarks/results/final20_nllb_large-v3.json
```

Correction can be evaluated without rerunning ASR:

```bash
PYTHONPATH=backend python scripts/run_benchmarks.py \
  --providers '' \
  --correction gemma \
  --reuse-asr-report benchmarks/results/full.json \
  --output benchmarks/results/gemma-suggestions.json
```

## Resources still needed

The next release benchmark needs material from the actual deployment domain:

1. At least 30 to 60 minutes of consented mosque or lecture audio covering the
   expected microphones, room echo, background noise, speakers, and dialects.
2. A word-faithful Arabic transcript with timestamps. Keep natural repetitions
   and do not silently rewrite speech into canonical Quran or Hadith.
3. A trusted English translation aligned to the same segments.
4. Span labels for Quran and Hadith with accepted ayah keys or collection and
   Hadith numbers. Mark uncertain labels explicitly.
5. Review by a qualified Arabic-English reviewer and a qualified Islamic
   reference reviewer.
6. Confirmation of the production translation edition and its display and
   redistribution rights.

Recommended delivery is UTF-8 JSONL with one object per segment:

```json
{"audio":"lecture-01.wav","start":12.4,"end":20.8,"arabic":"...","english":"...","references":[{"kind":"quran","reference":"2:255","start_char":0,"end_char":42}],"reviewer":"..."}
```

The four negative controls now give an initial false-positive measurement, but
they are too few to establish production precision. See
`docs/resources-and-readiness.md` for acquisition steps, model-access steps,
licensing constraints, and the release decision.
