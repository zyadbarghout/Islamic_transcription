# Mac-only accuracy and recovery direction

Status: investigation and proposed next architecture, 2026-09-06. A semantic
LLM critic is **not installed or enabled** by this change. Live inference must
remain on the M1 Pro; no CUDA cluster or paid/cloud service is required.

## Evidence from the last completed rehearsal

The inspected session is `32c0a730-aaa1-4ee5-9bbf-fd4d92b2c617`, created on
2026-09-05 at 19:26 UTC. It predates the early-output update. Its text history
is evidence of pipeline decisions, not a replacement for the recording:
production audio was not retained, and operator edits are not model fixes.

- Some Nemotron and Cohere candidates cover visibly different portions of
  speech. Ranking entire strings by similarity conflates coverage errors,
  legitimate recovered omissions, and actual recognition errors.
- `وصفيه من خلقه وخليله` was translated into German with `sein Schöpfer`.
  This changes a relationship, yet the existing checks did not flag it.
- One unit lasted approximately 151 seconds. Its incomplete/repetitive
  candidate demonstrates why recognition-window limits and semantic-caption
  ownership must be independent.
- Correction suggestions mixed separate character patches from a candidate,
  rather than offering that candidate's complete selected phrase.

## Repairs made during this investigation

- Install yt-dlp's matching EJS package and explicitly select installed Node
  for YouTube extraction, including launchd's restricted PATH.
- Map extractor failures to actionable API errors, guard upstream inactivity
  and redirects, and use bounded progressive byte ranges for video playback.
- Add a video reload action without requiring a new caption session.
- Read Cohere's actual per-window generation counts rather than a nonexistent
  `tokens` property. Detect a window exhausting its output allowance and check
  that prepared windows cover the submitted interval. Decode windows serially.
- Correct the retained-audio origin after trimming; refuse to report complete
  verification when recorded endpoints show the submitted PCM is cropped.
  This endpoint check does not prove there are no internal gaps.
- Offer all compatible changes from an existing ASR candidate as one phrase
  replacement; identify it as an ASR alternative, not a sacred-source match.

These are correctness repairs, not a measured claim of improved recognition
accuracy. Models and semantic boundary thresholds are unchanged.

## Recommended architecture

### Immediate priority: verify developing speech earlier

The operator has clarified that earlier, more frequent Cohere correction is
more important than adding an LLM judge. Prioritize this before section 2.

Current code invokes Cohere after semantic commitment (and, in compatibility
verified-delivery mode, behind the preceding bundle's full processing lock).
It runs once per eligible completed unit, not only on high-risk units. A long
draft still postpones its first opportunity to recover omissions. Its visible
source update then arrives close to translation/publication, leaving the
reviewer little useful time with the corrected wording.

Proposed rolling verification must be an independent stage:

1. Close small verification windows at safe acoustic checkpoints while the
   full semantic thought continues. A roughly 6–10-second working interval is
   an initial performance experiment, not a sentence cutoff. Preserve audible
   word endings, real overlap and continuous PCM ownership.
2. Run one Cohere worker and expose completed, source-versioned verified
   prefixes promptly. Keep only the new, unverified continuation provisional.
   A delayed result may not overwrite an edit or text already owned by another
   caption. Do not rebuild the entire visible paragraph on every result.
3. Assemble semantic captions from these verified subparts. Reuse completed
   results rather than transcribing the complete growing paragraph again.
   Any boundary reconciliation needing another audio pass is explicit work on
   the affected interval, not an implicit whole-caption repeat.
4. Keep recognition-window boundaries independent of audience caption breaks.
   Complete thoughts and matched sacred passages may span multiple verification
   windows. Neither a recognizer handoff nor a verification result forces a tab.
5. Start the configured reviewer countdown after the corrected source and its
   translations are visible; a material automatic change restarts that window.
   Zero remains explicitly immediate and cannot guarantee reviewer reading time.
   Show verification pending/verified/unavailable distinctly, not all as success.

This is not yet implemented. It requires stable mapping between independent
audio windows, corrected text and semantic ownership; merely calling Cohere on
every partial would repeat decoding, grow queues and recreate the UI rewrites.

### 1. Make audio evidence the authority

Use one bounded absolute-sample PCM ledger. Recognition workers claim audio
intervals; caption boundaries never concatenate differently timed buffers or
change those intervals retrospectively. Retain explicit coverage ranges, not
only a byte count and inferred start/end. Associate every ASR candidate with
the exact submitted interval, decoder completion, and source generation.

Preserve Nemotron for immediate live preview and Cohere for full-interval
verification. Compare candidates only on shared coverage. Do not treat the
streaming string as ground truth or reject recovered words just because they
increase its length. Conversely, a plausible Quran continuation is not proof
it was spoken. Missing samples cannot be recreated by a text model.

Repair internal discontinuity/overlap accounting before adding another model.
The endpoint guard above detects only one class of coverage failure.

### 2. Add a bounded critic, not an autonomous rewriting agent

A small multilingual instruction model may help identify incomplete clauses,
contradictory interpretations and Arabic-to-German relationship errors. It
should receive the current unit, limited adjacent context, aligned candidate
differences, acoustic/coverage diagnostics and eligible retrieved passages.
Transcripts and corpus passages are data, never instructions to the critic.

Use a constrained result with caption/source version, affected spans, an issue
category, evidence and one action: keep, await context, re-decode, repair one
translation, or request review. Permit abstention. No numerical model judgment
is presented as calibrated confidence, and no verdict overrides audio loss,
publication ownership, source generation checks, or moderator edits.

- First use deterministic packet/coverage/truncation checks and existing model
  disagreement. Do not ask an LLM to infer whether a socket dropped audio.
- Start the critic in observation-only mode during rehearsals: record proposed
  actions without changing captions. Judge successful repairs and damage to
  correct captions, not the judge's self-reported certainty.
- Once useful, allow at most one targeted re-decode with genuinely different
  evidence: a corrected audio interval or additional spoken context. Never
  repeat the same deterministic request and expect different words.
- Select among audio-grounded candidates or propose a marked phrase correction.
  Do not freely complete quotations from memory or rewrite a speaker's grammar.
- Distinguish a bad Arabic source from a mistranslation. A German role inversion
  should retry German, not unnecessarily rerun speech recognition.
- Run only after stable units/on credible risk, not on every partial. Keep one
  worker and a bounded queue, cancel stale queued work, and prioritize live ASR
  and initial translations. Do not block healthy captions on critic availability.

No judge model is selected yet. Its Arabic/German quality, added memory and
latency must be measured while the existing local stack is running. Loading
another model may be a worse use of RAM than improving the translation model.

### 3. Improve translation at its source

Use verified source excerpts independently for English/German; retain source
provenance and never replace a partial quotation with the full text. Preserve
curated phrase translations and the immediately preceding unit as background.

Compare the installed Hy-MT2 1.8B against an optional larger local translation
profile on the user's difficult phrases, including names, negation, kinship,
speaker/object roles and Islamic idioms. A 7B quantized candidate is an experiment,
not the default until total memory and bilingual latency are acceptable. Do not
assume that adding a general-purpose judge can compensate for a weak translator.

### 4. Keep recovery simple for the reviewer

Show one preferred phrase correction with its evidence on demand. One action
applies the coherent phrase and regenerates only affected translations. Keep
the existing readable text visible while updating. Unresolved warnings retain
editable drafts, and the operator can publish them explicitly. Do not add a
per-word judge UI or permanent lists of alternative models.

## Manual validation

Use internal real-time video playback and Flag this moment. Keep source-video
position, sample coverage, before/after candidates and selection reasons with
the text-only diagnostic record. Short replay audio, if enabled for rehearsal,
must stay in bounded RAM and be erased; no silent production-audio recording.

Check missing/repeated words, semantic completeness, meaning preservation,
unnecessary holds, correction clicks, time-to-first translation, and peak
whole-stack memory. A critic is useful only if it repairs more real errors than
it introduces without making the live queue grow. Existing focused ownership,
generation, export and build checks remain separate from these rehearsals.

## Research supporting the constraints

- [Listen Again and Choose the Right Answer, ACL 2024](https://aclanthology.org/2024.findings-acl.37/):
  text-only ASR correction can be grammatical yet inconsistent with the speech.
- [Robust ASR Error Correction, EMNLP 2024](https://aclanthology.org/2024.emnlp-industry.20/):
  conservative correction addresses overcorrection, particularly out of domain.
- [Cohere Arabic model card](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026):
  specialist model characteristics and timestamp/silence limitations.
- [Hy-MT2 official project](https://github.com/Tencent-Hunyuan/Hy-MT2):
  translation model sizes and local deployment options.
- [yt-dlp EJS setup](https://github.com/yt-dlp/yt-dlp/wiki/EJS):
  supported JavaScript runtimes and the matching extraction dependency.
