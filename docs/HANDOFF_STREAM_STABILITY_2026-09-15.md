# Live stream stability handoff — 2026-09-15

## Outcome

The reported failure is fixed on `codex/integrate-verified-dual-asr`, deployed to the local launchd runtime, and verified through `http://127.0.0.1:8000/`.

The original session stopped producing useful captions after roughly 23 seconds. The corrected build completed a 100-second real-time Arabic capture using Nemotron live ASR, Speechmatics final ASR, DeepL English/German translation, and local citation lookup with:

- 1,000 accepted 100 ms audio packets
- 0 audio gaps
- 0 `local_asr_stream:RuntimeError` events
- 0 finalizer comparison timeouts
- 11 completed caption segments
- 6 Speechmatics-selected finals and 5 Nemotron-selected finals
- DeepL English and German output on all 11 segments
- citation lookup averaging 52.8 ms (0–122 ms)
- no continuously growing event queue

A separate 35-second stop/end regression run completed with 0 degraded events, 0 audio gaps, 4 completed segments, and a clean ended session.

## Root causes

### 1. Two recovery layers replaced the decoder simultaneously

`AdaptiveLocalSpeechSession` emitted `local_asr_stream:stalled_recovering` while it performed an internal, lossless stream replacement. `LiveAudioStream` treated every `local_asr_stream:*` status as fatal and immediately started a second outer engine replacement.

The two recovery paths raced each other. A stream could be closed while audio was being replayed to it, resulting in the visible `local_asr_stream:RuntimeError` and repeated fallback/restart cycles.

Fix: `stalled_recovering` is now an internal recoverable state. Only a real stream exception requests an outer engine replacement. Decoder progress resolves the matching `local_asr_stream` status.

### 2. Recovery replay sent the complete retained buffer in one message

When a stream stalled, the replacement received the entire retained utterance in a single WebSocket append. As the utterance grew, replay messages grew from seconds to tens of seconds of PCM. This overwhelmed the replacement manager, prevented stable text from appearing, and triggered another replacement.

Fix: replacement replay is limited to the same 1.68-second in-flight window used during normal capture. Additional retained audio advances only as the decoder acknowledges progress.

### 3. Healthy progress was incorrectly classified as a stall

The handoff check used `decoder progress stopped OR handoff is older than 2.4 seconds`. Therefore a healthy manager that continued acknowledging audio but needed more time to expose its first stable Arabic word was restarted solely because it was 2.4 seconds old.

Fix: a stall now requires actual absence of decoder progress. Quiet textless handoffs get a bounded six-second window before safe endpoint finalization, while acknowledged audio retains a single owner throughout.

### 4. Speechmatics was cancelled too early and mislabeled as Cohere

When Nemotron returned first, every non-adaptive verifier received only a 1.4-second comparison grace. Speechmatics normally needs longer for a 20–30-second batch final, so it was cancelled even though the configured final deadline was 12 seconds.

The task name was also hard-coded as `cohere_finalizer`, which made the UI show:

> Accuracy check took longer than expected · Nemotron result remains active

Fix: Speechmatics receives the full configured final deadline. Its events use `speechmatics_finalizer`, while Cohere continues to use `cohere_finalizer`. The English, Arabic, and German UI now describe Speechmatics failures as Speechmatics final-transcription failures rather than Cohere accuracy checks.

### 5. Normal session shutdown could emit a false degradation

The final audio tail can finish enrichment after Stop/End has fenced further audience publication. The completed tail then attempted automatic publication, correctly hit the ending-session guard, but surfaced that guard as an `enrichment_failed` `RuntimeError`.

Fix: a final bundle completed during shutdown is persisted as a translated, reviewable held caption with `session_ended_before_publication`. It no longer calls the forbidden publication path or emits a false degraded event.

## Citations assessment

Citations did not cause the ASR stoppage. In the failing session, the two published reference lookups took approximately 10 ms and 24 ms. In the 100-second regression run, all reference lookups completed in 0–122 ms and audio continued without a gap.

The local citation corpus is healthy: 6,236 Quran ayahs, 18,708 Quran translations, and 101,655 Hadith records are indexed. Probable or ambiguous Hadith matches remain review candidates and are not silently treated as verified citations. Broad candidate matching can still produce several review suggestions for ordinary religious language; that is a citation-quality/UI-noise issue, not a streaming failure.

## Files changed in this fix

- `backend/app/live_providers.py`
  - bounded stream replay
  - corrected stall detection and textless handoff finalization
  - provider-specific finalizer component names
  - full Speechmatics final deadline
  - matching stream recovery resolution
- `backend/app/live_service.py`
  - separated internal recovery from fatal engine replacement
  - provider-specific startup recovery events
  - graceful final-caption handling during session end
- `frontend-live/src/i18n.tsx`
  - accurate Speechmatics timeout/retry messages in English, Arabic, and German
- `backend/tests/test_live_v2.py`
  - regressions for bounded replay, recovery ownership, Speechmatics timing, and shutdown enrichment

## Verification completed

- Backend: `361 passed`
- Frontend unit tests: `5 passed`
- Frontend Playwright end-to-end tests: `43 passed`
- Frontend TypeScript check: passed
- Frontend production build: passed
- Real 100-second Speechmatics + DeepL soak: passed core streaming checks
- Real 35-second shutdown regression: passed with zero degradation
- Runtime readiness: `ready: true`, no warnings
- No new pending-task destruction, traceback, or runtime-error entries after the corrected runs

## How to use the current implementation

1. Open `http://127.0.0.1:8000/`.
2. Create or prepare a session.
3. Open **Advanced settings**.
4. For the tested cloud configuration:
   - allow Cloud APIs;
   - select **Speechmatics** for transcription;
   - select **DeepL** for translation;
   - choose English, German, or both;
   - use the default controls if this should become the starting configuration for future sessions.
5. Select the microphone or line input and start capture.
6. Nemotron supplies low-latency live words. At acoustic checkpoints, Speechmatics receives the complete owned PCM interval and may replace the Nemotron final when the selection policy prefers it.
7. Stop capture before ending the session. The final tail is drained, translated, and retained even if it finishes after publication has been fenced.

For a completely local session, keep Cloud APIs disabled and choose Nemotron with Local/Hy-MT translation.

## Provider status at handoff

| Provider | Status | Evidence / limitation |
| --- | --- | --- |
| Nemotron streaming ASR | Working, resident | Used throughout both real regression runs |
| Speechmatics ASR | Working, configured | Selected 6 of 11 finals in the 100-second run |
| Adaptive Nemotron + Cohere | Available | Cohere device check previously passed a 60-second sample in 6.42 seconds; its sidecar is provisioned on demand rather than resident |
| WhisperKit standalone | Configured, not resident | Readiness currently reports the recovery sidecar stopped; it can be started on demand |
| DeepL | Working, configured | English and German verified in both real runs |
| Local Hy-MT | Working, resident | Runtime readiness reports available |
| Auto translation | Working | Chooses an available configured provider |
| LibreTranslate | Not working | Configured endpoint is unreachable |
| Microsoft Translator | Not working | Key and region are not configured |
| Google Translate | Not working | API key is not configured |
| Smartcat | Not working | Account, API key, and profile are not configured |

The unavailable external translation providers cannot be repaired in code without valid service configuration. Advanced settings expose their real readiness reason and should prevent selecting an unavailable provider.

## Git and main-branch safety

- Worktree: `/Users/zyadbarghouth/Projects/iltp-integrate-verified-dual-asr`
- Working branch: `codex/integrate-verified-dual-asr`
- Remote base: `origin/main`
- `main` was not checked out, reset, rewritten, or modified.
- The integration branch contains the verified-dual-ASR merge plus the subsequent runtime/provider fixes.

Recommended handoff review:

```bash
cd /Users/zyadbarghouth/Projects/iltp-integrate-verified-dual-asr
git fetch origin
git status --short --branch
git log --oneline origin/main..HEAD
git diff --stat origin/main...HEAD
uv run pytest -q backend/tests
cd frontend-live
npm run typecheck
npm run test:unit
npm run test:e2e
```

Do not merge to `main` until the accumulated integration-branch diff has been reviewed. The currently running local application is already using this worktree, so the repaired behavior can be evaluated without touching `main`.
