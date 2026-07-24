# Evaluation-Driven Project Definition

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
