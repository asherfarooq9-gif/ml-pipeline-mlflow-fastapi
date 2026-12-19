# NOTE: not built in the authoring sandbox (no Docker daemon). Treat as untested until you run `make docker`.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 \
    MLP_HOST=0.0.0.0 MLP_PORT=8000

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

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
