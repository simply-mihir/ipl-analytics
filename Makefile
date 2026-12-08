.PHONY: install test lint cov train sync demo api bench docker smoke drift web

install:
	pip install -e ".[dev]"

lint:
	ruff check src app tests scripts

test:
	pytest -q

cov:
	pytest --cov --cov-report=term-missing

train:
	python -c "from src.models import build_and_save_all; build_and_save_all()"

sync:
	python scripts/sync_cricsheet.py --retrain

demo:
	streamlit run app/streamlit_app.py

api:
	uvicorn src.api:app --reload --port 8000

web:
	cd web && python -m http.server 8700

smoke:
	python scripts/smoke_test_api.py

drift:
	python scripts/drift_snapshot.py

bench:
	python scripts/benchmark_api.py --n 100

docker:
	docker compose up --build
