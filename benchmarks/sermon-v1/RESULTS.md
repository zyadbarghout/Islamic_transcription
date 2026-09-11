# SAT Mecca sermon evaluation — v1

## Corpus

- 60.20 minutes of development speech across 12 sermons.
- 30.06 minutes of locked test speech across 6 different sermons.
- 8,907 normalized Arabic reference words in total.
- Spoken PCM is unchanged. A documented 450 ms silence is inserted between
  SAT phrase chunks because the source dataset removed detected pauses while
  retaining only 200 ms at each edge.

SAT phrase cuts are not treated as semantic-boundary truth. Boundary metrics
remain unavailable until `boundaries.jsonl` receives human word-offset labels.

## Fast local baseline

| Split | WER | CER | RTF | Audio/pipeline incidents |
| --- | ---: | ---: | ---: | ---: |
| Development | 18.03% | 8.66% | 0.28–0.29 | 0 |
| Locked test | 18.17% | 11.23% | 0.28–0.30 | 0 |

The development result contains 689 substitutions, 304 deletions, and 80
insertions over 5,952 reference words. The locked result contains 251
substitutions, 253 deletions, and 33 insertions over 2,955 words. Per-sermon WER
varies substantially (8.4–36.1% in development and 11.4–36.0% in test), so the
aggregate must not be interpreted as uniform speaker performance.

## Verified-mode probe

Verified mode was run on two development sermons only:

- The hardest Fast-mode sermon improved from 36.1% to 16.6% WER.
- The easiest Fast-mode sermon changed from 9.6% to 14.3% WER.

This is not enough evidence to replace Fast output unconditionally. The UI's
two modes remain available, candidate provenance is retained, and no threshold
was tuned against the locked split.

## Reference findings

The benchmark exposed that deep reference discovery dropped new work while two
lookups were active. It now uses a bounded FIFO with one off-critical-path
worker, so every normal completed segment receives a deep lookup without
competing with transcription.

On the untouched test split, strict citation recall against the detector-derived
reference set was 90% (9/10). Apparent precision was 47% (9/19), but this is not
a trustworthy false-positive estimate: the comparison set is derived from the
older detector rather than a human Quran/Hadith annotation and therefore omits
some genuine quotations. Human citation labels are still required before
threshold tuning.

Generated detailed reports (ignored by Git) are:

- `benchmarks/results/sermon-v1/dev-nemotron-baseline.json` and `.html`
- `benchmarks/results/sermon-v1/test-nemotron-final.json` and `.html`
- `benchmarks/results/sermon-v1/dev-sermon-9-adaptive.json` and `.html`
- `benchmarks/results/sermon-v1/dev-sermon-13-adaptive.json` and `.html`
