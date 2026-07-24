# Architecture

## Current MVP

```mermaid
flowchart LR
  A[Browser microphone or audio upload] --> B[FastAPI audio endpoint]
  B --> C[Persist original audio fragment]
  B --> W[faster-whisper]
  W --> G[Optional Gemma correction suggestion]
  W --> T[Translation router]
  W --> R[Local Quran and Hadith matcher]
  G --> M[Reviewer queue]
  T --> M
  R --> M
  M --> E[In-memory lecture store]
  E --> S[WebSocket audience broadcast]
  E --> X[ZIP transcript and audio export]
```

The application runs in one FastAPI process. `TranslationService`,
`ReferenceService`, `Store`, and `EventHub` are deliberate replacement points
for independent model workers, durable storage, and a distributed event bus.
Original uploads and the generated reference index are stored below `data/`,
but lecture metadata and the asset registry remain in memory.

## Reference Review

Detected Quran and Hadith records are span-level suggestions. Each record
contains the exact transcript substring, character offsets, canonical source
text, confidence, source, and citation. Moderator mode requires an explicit
`Accept citation` action before the reference appears to the audience.

Selecting text and marking it Quran or Hadith performs another corpus search
limited to the selected kind. The selection itself is never treated as proof.
Unsupported selections return no citation.

When moderator mode is disabled, the backend accepts the highest-ranked
non-overlapping candidates whose confidence is at or above the lecture's
`reference_auto_accept_threshold`. The studio exposes this as a percentage and
new lectures default to 80%. Accepted annotations receive `auto_applied`
provenance without rewriting the ASR transcript into canonical source text.

## Export Contract

`GET /api/lectures/{lecture_id}/export` returns a ZIP containing:

- self-contained `transcript.html`
- readable `transcript.txt`
- complete `lecture.json`
- source and translated SRT subtitle tracks
- original uploaded audio fragments and an audio timing manifest

Server filesystem paths are removed from exported metadata.

## Production Milestones

1. Persist users, lectures, segments, decisions, and audio metadata in a database.
2. Add authenticated roles, secure sessions, CSRF protection, and an audit log.
3. Move audio to encrypted object storage with retention and deletion controls.
4. Run model work through bounded background queues with retry and cancellation.
5. Use a distributed event bus for multiple API processes.
6. Replace development Hadith sources with production-cleared, scholar-reviewed records.
7. Add TLS, rate limiting, structured telemetry, monitoring, and backup recovery.
