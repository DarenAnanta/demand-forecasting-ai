PY ?= .venv/bin/python

.PHONY: setup data eda experiment experiment-dev evaluate inventory pipeline api dashboard test mlflow

setup:            ## create venv and install dependencies (requires uv; macOS: brew install libomp)
	uv venv --python 3.12 .venv && uv pip install --python $(PY) -r requirements-dev.txt

data:             ## download + preprocess
	$(PY) scripts/download_data.py && $(PY) scripts/prepare_data.py

eda:
	$(PY) scripts/run_eda.py

experiment-dev:   ## quick pipeline check: 100 SKUs, last origin
	$(PY) scripts/run_experiments.py --n-skus 100 --origins -1 --tag dev_smoke --no-mlflow

experiment:       ## full experiment (~25 min on Apple M4)
	$(PY) scripts/run_experiments.py --tag main --save-models

evaluate:
	$(PY) scripts/evaluate.py --tag main

inventory:
	$(PY) scripts/run_inventory.py --tag main

pipeline: data eda experiment evaluate inventory

api:
	$(PY) -m uvicorn app.backend.main:app --port 8000

dashboard:
	$(PY) -m streamlit run app/frontend/app.py

test:
	$(PY) -m pytest -q

mlflow:
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db
