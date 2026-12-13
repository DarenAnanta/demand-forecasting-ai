PY ?= .venv/bin/python
TAG ?= v2

.PHONY: help setup data eda tune experiment ablation evaluate inventory pipeline api dashboard demo demo-stop demo-status test lint sync-db mlflow docker-up docker-down

help:             ## list targets
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/ -/'

setup:            ## create venv and install dependencies (requires uv; macOS: brew install libomp)
	uv venv --python 3.12 .venv && uv pip install --python $(PY) -r requirements-dev.txt

data:             ## download (checksum-verified) + preprocess with validation
	$(PY) scripts/download_data.py && $(PY) scripts/prepare_data.py

eda:              ## exploratory figures
	$(PY) scripts/run_eda.py

tune:             ## hyperparameter search on the 2 validation origins -> configs/tuned.yaml (~1.5 h on Apple M4)
	$(PY) scripts/tune.py --models moving_average random_forest xgboost lightgbm && $(PY) scripts/tune.py --models lstm

experiment:       ## 8 models x 5 origins, saves backtest + production models
	$(PY) scripts/run_experiments.py --tag $(TAG) --save-models --refit-full

ablation:         ## ablation variants on the 3 test origins
	$(PY) scripts/run_experiments.py --tag $(TAG)-ablation --split test --models naive_nocal moving_average_nocal arima_nocal lightgbm_no_calendar lightgbm_no_price lightgbm_no_same_weekday --no-mlflow

evaluate:         ## tables, statistical tests, figures -> experiments/results
	$(PY) scripts/evaluate.py --tag $(TAG)

inventory:        ## inventory policy simulation -> experiments/results
	$(PY) scripts/run_inventory.py --tag $(TAG)

pipeline: data experiment ablation evaluate inventory

api:              ## FastAPI on :8000 (docs at /docs)
	$(PY) -m uvicorn app.backend.main:app --port 8000

dashboard:        ## Streamlit on :8501 (needs the API)
	$(PY) -m streamlit run app/frontend/app.py

demo:             ## local demo: API + dashboard in the background, separate demo DB (see DEMO_GUIDE.md)
	scripts/demo.sh start

demo-stop:        ## stop the local demo started with `make demo`
	scripts/demo.sh stop

demo-status:      ## show whether the local demo is running
	scripts/demo.sh status

test:             ## unit, integration, API and dashboard tests with coverage
	$(PY) -m pytest -q --cov=src --cov=app --cov-report=term-missing:skip-covered

lint:
	$(PY) -m ruff check .

sync-db:          ## copy run records of $(TAG) into the database (idempotent)
	$(PY) scripts/sync_runs_to_db.py --tag $(TAG)

mlflow:           ## MLflow UI on http://127.0.0.1:5001 (port 5000 is taken by AirPlay on macOS)
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001

docker-up:        ## API + dashboard + PostgreSQL (run `make data experiment` first; API_PORT/UI_PORT override ports)
	docker compose up -d --build

docker-down:
	docker compose down
