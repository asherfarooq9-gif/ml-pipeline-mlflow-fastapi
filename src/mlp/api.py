"""FastAPI service: /predict (validated), /health, /metrics (Prometheus text counters).

Hardening (all configurable, see ``mlp.config.Settings``): request-body cap (413), optional
``X-API-Key`` on /predict and /metrics (which also disables /docs), per-client token bucket (429).
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from mlp.config import Settings
from mlp.data import FEATURES
from mlp.registry import LoadedModel, load_registered
from mlp.security import (
    API_KEY_HEADER,
    BodyLimitMiddleware,
    TokenBucket,
    client_id,
    keys_match,
)

log = logging.getLogger("mlp.api")
BUSINESS_ROUTES = frozenset({"/predict"})


class Applicant(BaseModel):
    """One loan applicant. Bounds mirror the pandera training schema; unknown fields rejected."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=18, le=100)
    income: float = Field(ge=1_000, le=5_000_000)
    loan_amount: float = Field(ge=500, le=1_000_000)
    loan_term_months: Literal[12, 24, 36, 48, 60]
    employment_years: float | None = Field(default=None, ge=0, le=60)
    prior_delinquencies: int = Field(ge=0, le=50)
    credit_utilization: float = Field(ge=0, le=1.5)
    home_ownership: Literal["rent", "mortgage", "own"]
    loan_purpose: Literal["debt_consolidation", "car", "education", "home_improvement", "business"]


class Prediction(BaseModel):
    """Default probability and the cost-optimal decision."""

    default_probability: float
    decision: Literal["approve", "decline"]
    threshold: float
    model_version: str


class Counters:
    """Thread-safe in-process counters rendered in Prometheus exposition format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._c: Counter[str] = Counter()

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._c[name] += n

    def render(self) -> str:
        with self._lock:
            items = sorted(self._c.items())
        return "".join(f"# TYPE {k} counter\n{k} {v}\n" for k, v in items)


class RequestCountMiddleware:
    """Count requests to business routes only; probes (/health, /metrics) and 404s are skipped.

    ``try/finally`` guarantees the request is counted even when an exception propagates out of
    the app (reported as a 500), which a ``response = await call_next(...)`` version would miss.
    """

    def __init__(self, app: ASGIApp, counters: Counters, routes: frozenset[str]) -> None:
        self.app = app
        self.counters = counters
        self.routes = routes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] not in self.routes:
            await self.app(scope, receive, send)
            return
        status = 500  # what the client sees if the app raises before responding

        async def capture(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            self.counters.inc("http_requests_total")
            if status >= 400:
                self.counters.inc("http_errors_total")


def predict_one(model: LoadedModel, applicant: Applicant) -> Prediction:
    """Score one applicant with exactly the offline pipeline (single code path)."""
    frame = pd.DataFrame([applicant.model_dump()])[FEATURES]
    p = float(model.pipeline.predict_proba(frame)[0, 1])
    return Prediction(
        default_probability=p,
        decision="decline" if p >= model.threshold else "approve",
        threshold=model.threshold,
        model_version=model.version,
    )


def create_app(
    settings: Settings | None = None, loader: Callable[[Settings], LoadedModel] = load_registered
) -> FastAPI:
    """App factory; ``loader`` is injectable so tests can avoid MLflow if they want."""
    cfg = settings or Settings()
    counters = Counters()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model = loader(cfg)  # fail at startup, not on first request
        log.info("loaded model v%s", app.state.model.version)
        yield

    secret = cfg.api_key.get_secret_value() if cfg.api_key else None
    docs_off = secret is not None  # do not advertise the schema/UI of a protected API
    app = FastAPI(
        title="Credit risk scoring (synthetic demo)",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if docs_off else "/docs",
        redoc_url=None if docs_off else "/redoc",
        openapi_url=None if docs_off else "/openapi.json",
    )
    bucket = TokenBucket(cfg.rate_limit_per_minute, cfg.rate_burst)

    def rate_limit(request: Request) -> None:
        # Runs before the key check so key guessing is throttled too.
        allowed, retry = bucket.allow(client_id(request.scope))
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(max(1, int(retry) + 1))},
            )

    def require_key(request: Request) -> None:
        if secret is not None and not keys_match(request.headers.get(API_KEY_HEADER), secret):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    guard = [Depends(rate_limit), Depends(require_key)]

    # Added first = innermost. Counting wraps the body limit so 413s are counted as errors.
    app.add_middleware(BodyLimitMiddleware, max_bytes=cfg.max_body_bytes)
    app.add_middleware(RequestCountMiddleware, counters=counters, routes=BUSINESS_ROUTES)

    @app.get("/health")
    def health() -> dict[str, str]:
        model: LoadedModel | None = getattr(app.state, "model", None)
        if model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return {"status": "ok", "model_version": model.version}

    @app.post("/predict", response_model=Prediction, dependencies=guard)
    def predict(applicant: Applicant) -> Prediction | JSONResponse:
        try:
            result = predict_one(app.state.model, applicant)
        except Exception:
            log.exception("prediction failed")
            raise HTTPException(status_code=500, detail="prediction failed") from None
        counters.inc("predictions_total")
        counters.inc(f"predictions_{result.decision}_total")
        return result

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=guard)
    def metrics() -> str:
        return counters.render()

    return app
