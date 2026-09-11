.PHONY: install build-ui dev dev-ui test typecheck up down

install:
	uv sync
	npm ci --prefix frontend-live

build-ui:
	npm run build --prefix frontend-live

dev: build-ui
	PYTHONPATH=backend uv run uvicorn app.main:app --reload --port 8000

dev-ui:
	npm run dev --prefix frontend-live

test:
	PYTHONPATH=backend uv run pytest backend/tests -q

typecheck:
	npm run typecheck --prefix frontend-live

up:
	docker compose up --build

down:
	docker compose down
