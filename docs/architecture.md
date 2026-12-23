# Bayān v2 architecture

## Live data flow

```mermaid
flowchart LR
  A[AudioWorklet · 16 kHz PCM16] --> B[Capture lease + bounded packet queue]
  B --> V[Silero VAD]
  V --> N[Persistent Nemotron cached stream]
  N --> D[Semantic ASR risk evaluation]
  D -. risky unit only .-> C[Selective Cohere final]
  C --> D
  D --> S[SQLite segment]
  S --> R[Bounded local Quran and Hadith candidates]
  S --> T[Two-slot Hy-MT2 English + German bundle]
  T --> Q[Chronological review queue]
  R --> Q
  Q --> E[Revisioned event broker]
  E --> M[Moderator devices]
  E --> P[Projector and audience phones]
```

The macOS venue edge runs FastAPI, native FluidAudio/Nemotron Core ML,
on-demand WhisperKit recovery, selective Cohere through MLX, and Hy-MT2 through
llama.cpp/Metal. All inference endpoints bind to
loopback. The LAN proxy carries moderator and audience HTTP/WebSocket traffic;
there is no hosted inference or public caption relay in the live path.

## Capture and recovery

One device owns the session's capture lease. A reconnect from the same browser
reattaches within six seconds; another moderator must explicitly take over.
Packets receive cumulative acknowledgements after entering a 30-second RAM
queue. Replayed packets are ignored, and a small forward window is reordered
before a real gap is emitted. Each utterance is sent once to a persistent native
PCM WebSocket. Nemotron carries its encoder/decoder cache forward and emits
append-only text while receiving 560 ms chunks. An acoustic final only flushes
remaining cached frames; there is no rolling WAV upload or whole-utterance
re-decode. The edge emits `audio.gap` before dropping any real packet.

A caption is cut where a phrase ends: a small learned score for the words
around the gap (`phrase_ends.py`) plus the speaker's pause, as soon as one word
of the next phrase is stable (`caption_boundaries.py`).

Finalized utterance audio is retained only in bounded RAM while it joins the
current semantic unit. Posterior statistics, forced boundaries, gaps,
implausible word rate, sanitizer removals, and strong sacred-text near-matches
can trigger one Cohere pass over that completed unit. A four-second automatic
timeout cannot block Nemotron or create a degraded banner. Cohere is rejected
if it omits too much content; major disagreement stores both candidates and
forces review. Audio is overwritten immediately after that decision.

## Durable text and review

SQLite WAL stores sessions, segments, text revisions, reference decisions,
events, and audit records. Audio is absent from the schema and filesystem.
Segment mutations use `expected_revision`; conflicts show both moderator
versions instead of overwriting either. A terminal-punctuation unit waits 350
ms, an ordinary complete utterance waits one second, a dependent tail may wait
up to three seconds, and the hard unit limit is 15 seconds. English and German
decode concurrently and publish atomically, while publication remains strictly
chronological.

Exact complete Quran matches and unique eight-token Quran excerpts may use
pinned QuranEnc translations. High-margin Hadith matches use the complete local
nine-collection index and reviewed HadeethEnc wording only when the aligned
spoken clause is safe. Canonical replacement operates only on the spoken span;
ambiguous references publish as ordinary speech without a citation.

Once Arabic, both translations, and the final reference decision are ready,
the segment is published. In the default mode nothing waits for a reviewer:
a caption with evidence of an error (engines disagree, missing content, lost
audio, a translation that failed its checks after another engine) is
published marked "may contain errors" (`caption_outputs.output_status`); only
a moderator's **Hold**, an edit in progress, or the review-all policy holds
it back.

## Interface

`/api/v2` is the only API.
