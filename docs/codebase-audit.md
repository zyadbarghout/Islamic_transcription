# Codebase Audit

> Historical v1 audit. The production live path has since moved to `/api/v2`;
> see [architecture.md](architecture.md) for the current local-only design.
> Findings below apply only to the retained upload-based research adapters.

Audit date: 2026-07-26

## Scope

The audit covered the FastAPI contracts and service adapters, local reference
matcher, audio upload lifecycle, export behavior, reviewer and audience
frontends, tests, dependency declarations, Compose configuration, repository
boundaries, documentation, and browser behavior.

## Corrected in This Pass

- Persist successful audio uploads instead of deleting them after ASR.
- Add a ZIP export containing transcript HTML/TXT/JSON, SRT tracks, references,
  translations, audio metadata, and original audio files.
- Replace unconditional moderator-created references with corpus-backed,
  reviewer-accepted suggestions.
- Move automatic reference confidence to a per-lecture setting with an 80%
  default and reviewer UI control.
- Prevent a common Islamic greeting from being mislabeled as Hadith merely
  because it occurs inside longer canonical records.
- Escape audience-rendered transcript, translation, and reference values before
  inserting HTML.
- Restrict default CORS origins and HTTP methods instead of allowing every origin.
- Enforce a configurable 500 MB upload limit and sanitize stored filenames.
- Remove unused database, Redis, JWT, and password-hashing dependencies.
- Remove unused infrastructure services from Compose and add persistent data and
  model-cache mounts.
- Ignore credentials, uploaded audio, generated indexes, model weights,
  benchmarks, downloaded corpora, and embedded corpus Git history.
- Replace dead sidebar controls with working application links.
- Add install helpers for Argos models and Hadith corpora.
- Rewrite setup, provider, credential, corpus, export, testing, and production
  documentation to match actual behavior.

## Remaining High-Priority Risks

1. Lecture metadata, segment decisions, and the audio asset registry are held in
   memory and disappear on process restart.
2. There is no authentication, authorization, CSRF protection, or role model.
3. There is no rate limiting, inference queue, backpressure, or concurrency cap.
4. Uploaded audio is stored unencrypted on the local filesystem and has no
   retention/deletion workflow.
5. WebSocket fan-out works only inside one API process.
6. Provider calls and model inference do not yet have production-grade retries,
   cancellation, durable metrics, or distributed tracing. The current
   `Server-Timing` and `/api/performance` registry are process-local diagnostics.
7. Hadith sources include development and automatically segmented records;
   corpus licenses and scholarly review must be finalized for the intended use.
8. Live quality still needs representative room, microphone, accent, and network
   testing with qualified reviewers.
9. The repository has no selected open-source license.

## Verification

- `71` backend tests passed.
- Python modules and helper scripts compile successfully.
- Shell helper syntax checks passed.
- Chrome desktop workflow verified: session creation, reviewer queue, edit and
  retranslation, citation candidate display/acceptance, publish transition,
  automatic-mode threshold persistence, and ZIP download.
- Chrome console reported no warnings or errors during the tested workflow.
- Export archive contents and server-path redaction were tested automatically.
- Literal secret scan found no credential values outside ignored `.env` data.
- A Docker image build was not run because Docker is unavailable on the audit
  machine. Run `docker compose build` in CI or on a Docker-equipped host before
  accepting container changes.

## Release Decision

The project is ready for source sharing and private, moderator-supervised pilot
testing. It is not ready for an unattended or untrusted public production
deployment until the high-priority risks above are addressed.
