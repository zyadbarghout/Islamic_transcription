# Resources, Review, and Release Readiness

## Resources acquired

The benchmark manifest now contains 20 clips from:

- A four-Hadith lecture excerpt used only for local research.
- MIT-licensed Quran recitation samples.
- Apache-2.0 Quran/Hadith speech samples.
- Four Islamweb lectures with publisher-written Arabic transcripts and explicit
  Quran/Hadith HTML markup. Islamweb permits personal, non-commercial downloads
  but does not permit public redistribution without written approval, so these
  clips must remain local.
- Two sequences from the CC BY 4.0 Sermon Audio and Text (SAT) dataset, which
  contains 21,253 synchronized Friday-sermon audio/transcript chunks.

Every item records its source URL, license status, redistribution status,
transcript provenance, English-reference quality, expected citations, and fetch
recipe. Run `scripts/fetch_benchmark_data.py` to reproduce the local media.

## Resources still needed

### Optional Cohere Transcribe Arabic comparison

The new Apache-2.0 Cohere Arabic ASR model is gated on Hugging Face. This is no
longer a blocker because Whisper transcription is the accepted baseline, but it
remains a useful future comparison.

1. Sign in at
   `https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026`.
2. Accept the model access conditions.
3. Create a read-only token at `https://huggingface.co/settings/tokens`.
4. Authenticate locally without putting the token in chat:

   ```bash
   .venv-cohere/bin/hf auth login
   ```

5. Verify access:

   ```bash
   .venv-cohere/bin/hf download \
     CohereLabs/cohere-transcribe-arabic-07-2026 config.json
   ```

The isolated Transformers 5.4 runtime and
`scripts/run_cohere_asr_benchmark.py` are already prepared.

### Deployment-domain recordings

Public corpora do not reproduce the exact microphones, room echo, audience
noise, dialects, and speaking pace of the intended mosques.

1. Obtain recorded consent from the speaker and venue.
2. Record at least 30 to 60 minutes across three or more speakers.
3. Include the actual lapel, lectern, room, and streaming setup expected in
   production.
4. Preserve the original recording and provide a mono WAV derivative. A
   16 kHz WAV is sufficient for ASR; retaining the original 48 kHz recording is
   recommended.
5. Include quiet speech, reverberation, audience noise, code-switching,
   unscripted commentary, Quran, and Hadith.
6. Do not normalize the transcript into ideal Arabic. It must record what was
   spoken, including repetitions and incomplete quotations.

### Human reference material

The model-authored English references are intentionally marked `silver` and
`human_review_required`.

1. Ask a qualified Arabic-English reviewer to edit each silver translation.
2. Ask a qualified Islamic-reference reviewer to verify citation IDs,
   quotation boundaries, and whether each quotation is full, partial, or a
   paraphrase.
3. Record reviewer name or stable ID, date, source edition, and status.
4. Decide which Quran translation edition can be displayed and redistributed
   in production.

### Islamweb permission

The Islamweb samples are suitable for private evaluation but not a public
benchmark download.

1. Contact Islamweb and identify the exact lecture URLs.
2. Request written permission to redistribute short audio and transcript
   excerpts as an attributed, non-commercial benchmark.
3. Ask whether derived model outputs may be published.
4. Until approval is received, keep `redistribution: false` and do not deploy
   those files with a public service.

### Hadith source

The current SQLite database is preferable to a request-time API for latency and
availability, but not every local record has the same editorial quality.

1. Continue the existing Sunnah.com API request through its official developer
   page or GitHub issue tracker.
2. Ask specifically for a versioned Arabic-English offline export and its
   redistribution terms. Sunnah.com currently says an offline dump is not yet
   available.
3. Do not import scraped bilingual repositories into production until their
   source permission and license are clear.
4. Keep LK Bukhari exact matches as verified, other LK automatic segmentation
   as probable, and Sanad development records as probable.
5. Add a human approval table rather than modifying canonical imported rows.

## Exact reference annotations

An exact annotation identifies the characters in the faithful Arabic
transcript that belong to a source quotation. It is not simply a label on the
whole segment.

```json
{
  "kind": "quran",
  "reference": "35:28",
  "coverage": "partial_verse",
  "start_char": 207,
  "end_char": 238,
  "quoted_arabic": "إنما يخشى الله من عباده العلماء",
  "annotation_source": "publisher_html_ayat_markup"
}
```

`start_char` is inclusive and `end_char` is exclusive. `coverage` should be one
of `complete_verse`, `complete_verses`, `partial_verse`, `excerpt`, or
`paraphrase`. A paraphrase should never trigger automatic replacement with
canonical text. Negative-control segments use an empty annotations array.

The test suite verifies that every recorded span exactly slices the associated
Arabic transcript. Multi-verse passages use `reference_groups` so retrieval
recall measures every verse, while alternate numbering systems remain aliases
within one group.

## Credential rotation

Credentials pasted into a chat should be treated as exposed because chat
history, exports, logs, browser synchronization, or screenshots may retain
them.

1. Revoke both previously shared client secrets in the provider dashboard.
2. Generate separate replacement credentials for pre-production and
   production.
3. Store them only in `.env` or a hosting secret manager.
4. Restrict scopes to read-only content access and restrict origins or IPs when
   the provider supports it.
5. Restart the backend and verify the old credentials no longer work.
6. Audit repository history and deployment logs for accidental copies.

The local Quran path does not require these credentials. Keep the Quran
Foundation integration disabled unless it is deliberately used as an optional
fallback or update source.

## Current release decision

The project is appropriate for a private, moderator-supervised pilot. It is not
ready for an unattended public production launch.

Production blockers include:

- More deployment-domain evaluation and human-reviewed translations.
- Authentication, authorization, rate limiting, abuse controls, and TLS.
- Persistent lecture and segment storage instead of the in-memory store.
- A durable job queue and concurrency limits for model inference.
- Redis-backed WebSocket fan-out for multiple server processes.
- Monitoring, backups, data retention controls, and a deletion workflow.
- Written rights for any publicly served benchmark or lecture media.
- A defined human escalation policy for uncertain sacred-text references.

Free hosting is possible for a demonstration, not for a reliable live service.
A Hugging Face Space offers free CPU hardware, but sleeps when unused and will
be slow for Whisper large-v3, NLLB, Gemma, or Cohere ASR. Render's free web
service also sleeps and has an ephemeral filesystem. Static frontends can be
hosted free, but the current backend needs persistent storage and substantial
inference compute. A practical pilot should use paid GPU inference or keep
inference on a mosque-owned machine and expose only a secured relay.
