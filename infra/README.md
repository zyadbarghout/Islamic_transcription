# Infrastructure

The root Compose file runs the current single-process FastAPI application and
persists `data/` plus the Hugging Face model cache. It intentionally does not
start PostgreSQL, Redis, or Qdrant because the MVP does not use them yet.

For an internet-facing deployment, place a TLS reverse proxy in front of
`/api`, `/ws`, `/`, and `/audience`, then add durable database and object
storage, authenticated roles, rate limiting, background model workers, and
centralized telemetry. See [architecture](../docs/architecture.md) and the
[production checklist](../README.md#production-checklist).
