.PHONY: install build-ui dev dev-ui test test-legacy typecheck check eval-quick eval eval-live eval-mecca eval-extra eval-fast caption-report eval-translation eval-translators up down

PY = PYTHONPATH=backend uv run
# Real-audio evaluations use the running local sidecars (Nemotron, Hy-MT,
# Cohere) and the .env provider configuration.
EVAL = set -a && . ./.env && set +a && .venv/bin/python scripts/run_sermon_evaluation.py
RESULTS = benchmarks/results/sermon-v1

install:
	uv sync
	npm ci --prefix frontend-live

build-ui:
	npm run build --prefix frontend-live

dev: build-ui
	PYTHONPATH=backend uv run uvicorn app.main:app --reload --port 8000

dev-ui:
	npm run dev --prefix frontend-live

# Fast unit tests (~1 min). The disabled v1 lecture API is excluded.
test:
	$(PY) pytest backend/tests -q

test-legacy:
	RUN_LEGACY_TESTS=1 $(PY) pytest backend/tests -q

typecheck:
	npm run typecheck --prefix frontend-live

# Everything that runs without models: unit tests, typecheck, browser e2e.
check: test typecheck
	npm run test:unit --prefix frontend-live
	npm run test:e2e --prefix frontend-live

# Both run the production default: Nemotron live + Cohere check per caption
# (Verified mode). Accelerated pace overloads Cohere a little, so a few more
# captions time out than at real time.
# ~2 min: one real 5-minute sermon. Catches lost/duplicated captions and
# stalls that unit tests cannot.
eval-quick:
	$(EVAL) --split dev --mode adaptive --caption-delivery verified --ids sat_sermon_1_dev --output $(RESULTS)/quick.json
	$(PY) python scripts/caption_report.py $(RESULTS)/quick.json

# ~20 min: the full 60-minute development split with human transcripts.
eval:
	$(EVAL) --split dev --mode adaptive --caption-delivery verified --output $(RESULTS)/dev-latest.json
	$(PY) python scripts/caption_report.py $(RESULTS)/dev-latest.json

# ~16 min: what the audience experiences. Three dev sermons (one easy, two
# hard) at real time through the full default pipeline including DeepL, then
# latency (incl. waiting behind held captions) and per-caption quality.
eval-live:
	$(EVAL) --split dev --mode adaptive --caption-delivery verified --pace realtime --translation deepl \
		--ids sat_sermon_1_dev sat_sermon_9_dev sat_sermon_45_dev --output $(RESULTS)/live-latest.json
	$(PY) python scripts/latency_report.py $(RESULTS)/live-latest.json
	$(PY) python scripts/caption_report.py $(RESULTS)/live-latest.json

# ~55 min: eight complete Mecca khutbahs in natural audio, scored against the
# published khutbah text (fetch once: scripts/fetch_mecca_khutbahs.py).
eval-mecca:
	$(EVAL) --suite mecca --mode adaptive --caption-delivery verified --output $(RESULTS)/mecca-latest.json
	$(PY) python scripts/caption_report.py $(RESULTS)/mecca-latest.json

# ~55 min: 32 more SAT sermons, never used for tuning
# (fetch once: scripts/fetch_sermon_evaluation.py --split extra).
eval-extra:
	$(EVAL) --split extra --mode adaptive --caption-delivery verified --output $(RESULTS)/extra-latest.json
	$(PY) python scripts/caption_report.py $(RESULTS)/extra-latest.json

# ~17 min: Fast mode (Nemotron only, no Cohere check).
eval-fast:
	$(EVAL) --split dev --mode nemotron --output $(RESULTS)/dev-fast.json

# WER, caption length and how wrong held vs published captions are, for any
# report: make caption-report R=benchmarks/results/sermon-v1/dev-latest.json
caption-report:
	$(PY) python scripts/caption_report.py $(R)

# ~10 min after `make eval`: is a bad caption caused by ASR or by translation?
eval-translation:
	set -a && . ./.env && set +a && .venv/bin/python scripts/run_translation_attribution.py $(RESULTS)/dev-latest.json

# Translate 30 real captions with each candidate and write a blind review
# sheet; score it, then reveal with: scripts/compare_translators.py --score F
# Add HY7=http://127.0.0.1:8091 when a Hy-MT2-7B llama-server runs there.
eval-translators:
	set -a && . ./.env && set +a && .venv/bin/python scripts/compare_translators.py $(RESULTS)/dev-latest.json $(if $(HY7),--hy7-url $(HY7))

up:
	docker compose up --build

down:
	docker compose down
