.PHONY: dev test up down

dev:
	PYTHONPATH=backend uvicorn app.main:app --reload --port 8000

test:
	PYTHONPATH=backend pytest backend/tests -q

up:
	docker compose up --build

down:
	docker compose down
