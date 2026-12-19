# UNVERIFIED: not built in the authoring sandbox (no Docker daemon). Run `make docker` to verify.
# Base image pinned by multi-arch index digest (tag python:3.13-slim, resolved 2026-12-19).
FROM python:3.13-slim@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 \
    MLP_HOST=0.0.0.0 MLP_PORT=8000

WORKDIR /app
# Fully pinned, hash-verified, runtime-only lock (no test/lint tools). Regenerate: `make lock`.
COPY requirements-runtime.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements-runtime.lock

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

# Train at build time so the image is self-contained: the MLflow registry stores ABSOLUTE
# artifact paths, so training and serving must happen at the same path (/app).
# The data is synthetic and generated deterministically; no network access is needed.
RUN python -m mlp.train

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["python", "-m", "mlp.serve"]
