VENV ?= .venv
PY := $(VENV)/bin/python
export MLFLOW_DISABLE_TELEMETRY=true
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: install train test lint serve drift audit docker clean

install:
	python3 -m venv $(VENV)
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

train:  ## generate data, tune, evaluate, log + register in MLflow (writes artifacts/report.json)
	$(PY) -m mlp.train

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check . && $(VENV)/bin/ruff format --check . && $(VENV)/bin/mypy

serve:  ## requires `make train` first
	$(PY) -m mlp.serve

drift:  ## PSI/KS: training reference sample vs the latest synthetic months
	$(PY) scripts/make_late_batch.py
	-$(PY) -m mlp.drift --reference artifacts/reference_sample.csv --current artifacts/late_batch.csv --out artifacts/drift_report.json

audit:
	$(VENV)/bin/pip-audit -r requirements.lock --no-deps --disable-pip
	$(VENV)/bin/bandit -q -r src

docker:
	docker build -t ml-pipeline-mlflow-fastapi .

clean:
	rm -rf artifacts mlruns mlflow.db data .pytest_cache .mypy_cache .ruff_cache .coverage
