VENV ?= .venv
PY := $(VENV)/bin/python
export MLFLOW_DISABLE_TELEMETRY=true
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: install train test lint serve drift audit lock docker clean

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
	@# exit 1 = drift flagged (the expected demo outcome); any other non-zero code is a real failure
	@$(PY) -m mlp.drift --reference artifacts/reference_sample.csv --current artifacts/late_batch.csv --out artifacts/drift_report.json; \
	rc=$$?; \
	if [ $$rc -eq 1 ]; then echo "drift flagged (exit 1): expected for the built-in late-month shift"; \
	elif [ $$rc -ne 0 ]; then echo "drift check FAILED (exit $$rc)" >&2; exit $$rc; fi

audit:
	$(VENV)/bin/pip-audit -r requirements.lock --no-deps --disable-pip
	$(VENV)/bin/pip-audit -r requirements-runtime.lock --no-deps --disable-pip
	$(VENV)/bin/bandit -q -r src

lock:  ## regenerate the hash-pinned runtime-only lock used by the Dockerfile (needs `uv`)
	uv pip compile requirements.txt --generate-hashes --python-version 3.13 --python-platform linux -o requirements-runtime.lock

docker:
	docker build -t ml-pipeline-mlflow-fastapi .

clean:
	rm -rf artifacts mlruns mlflow.db data .pytest_cache .mypy_cache .ruff_cache .coverage
