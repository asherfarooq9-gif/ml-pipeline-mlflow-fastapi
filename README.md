# ml-pipeline-mlflow-fastapi

An end-to-end classical-ML project: validated data -> leakage-safe split -> sklearn `Pipeline` -> logistic baseline -> Optuna-tuned XGBoost -> imbalance-aware evaluation with bootstrap CIs -> slice metrics -> cost-based threshold -> MLflow tracking + model registry -> FastAPI service -> drift check.

> **The data is SYNTHETIC.** It is generated locally by `src/mlp/data.py` from a hand-written logistic model with a fixed seed. Nothing here is evidence of real-world credit-scoring performance. The point of the project is the engineering, not the numbers.

## Architecture

```mermaid
flowchart LR
  G[generate synthetic data<br/>fixed seed] --> V[pandera schema<br/>fail loudly]
  V --> S[stratified 60/20/20 split<br/>+ time-based variant]
  S --> B[baseline: LogReg]
  S --> O[Optuna 15 trials<br/>CV PR-AUC on train]
  O --> X[XGBoost pipeline<br/>fit on train only]
  X --> T[threshold from cost matrix<br/>chosen on validation]
  X --> E[test report: PR-AUC, recall@precision,<br/>Brier, calibration, bootstrap CIs,<br/>slice metrics, permutation importance]
  X --> M[(MLflow: params, metrics,<br/>artifacts, registry alias 'champion')]
  M --> A[FastAPI /predict /health /metrics]
  X --> R[reference sample] --> D[drift CLI: PSI + KS]
```

## Quickstart

```bash
make install     # venv + pinned deps
make train       # ~1 min: data -> tune -> evaluate -> log + register in MLflow (local sqlite + ./mlruns)
make test        # 99 tests
make serve       # http://127.0.0.1:8000/docs  (needs `make train` first; /docs is off when MLP_API_KEY is set)
make drift       # PSI/KS of the reference sample vs the latest synthetic months (CLI exit: 0 none, 1 drift flagged, 2 unusable input; make fails on anything but 0/1)
make lock        # regenerate requirements-runtime.lock (hash-pinned, runtime-only; used by the Dockerfile)
make lint        # ruff + mypy
make audit       # pip-audit + bandit
```

```bash
curl -s -XPOST localhost:8000/predict -H 'content-type: application/json' -d '{
  "age":35,"income":60000,"loan_amount":15000,"loan_term_months":36,"employment_years":null,
  "prior_delinquencies":2,"credit_utilization":0.8,"home_ownership":"rent","loan_purpose":"car"}'
# {"default_probability":0.2659,"decision":"decline","threshold":0.13,"model_version":"1"}
```

Invalid input (out-of-range, unknown category, extra field) returns HTTP 422; `/health` returns 503 if no model is loaded; startup fails if the registry has no `champion` alias or the threshold tag is missing. `/metrics` exposes Prometheus-style counters (`http_requests_total`, `http_errors_total`, `predictions_total`, `predictions_{approve,decline}_total`).
With `MLP_API_KEY` set, add `-H "X-API-Key: $MLP_API_KEY"` to `/predict` and `/metrics` calls.
Browse experiments with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Configuration (env vars, prefix `MLP_`, see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `SEED` | 42 | seeds data, splits, CV, Optuna, XGBoost, bootstrap |
| `N_ROWS` | 20000 | synthetic rows |
| `TRACKING_URI` | `sqlite:///mlflow.db` | local MLflow backend (tracking + registry); artifacts in `./mlruns` |
| `MODEL_NAME` / `MODEL_ALIAS` | `credit-risk-xgb` / `champion` | what the API loads |
| `OPTUNA_TRIALS` / `CV_FOLDS` | 15 / 3 | fixed tuning budget |
| `BOOTSTRAP_SAMPLES` | 1000 | bootstrap resamples for CIs |
| `COST_FN` / `COST_FP` | 8 / 1 | cost matrix: missed default vs wrongly declined good applicant |
| `TARGET_PRECISION` | 0.30 | precision for "recall at fixed precision" |
| `HOST` / `PORT` | 127.0.0.1 / 8000 | API bind (Docker sets 0.0.0.0, which requires `API_KEY`) |
| `API_KEY` | unset | if set (>= 16 chars): `/predict` and `/metrics` need header `X-API-Key`, and `/docs`, `/redoc`, `/openapi.json` are disabled. `/health` stays open for probes |
| `AUTH_DISABLED` | false | explicit opt-out: allow a non-loopback `HOST` with no `API_KEY` (the server otherwise refuses to start) |
| `MAX_BODY_BYTES` | 16384 | request-body cap, enforced on the streamed byte count; larger bodies get 413 |
| `RATE_LIMIT_PER_MINUTE` / `RATE_BURST` | 600 / 60 | per-client-address token bucket on `/predict` and `/metrics` (429 + `Retry-After`); applied before the key check, so key guessing is throttled. `X-Forwarded-For` is not trusted: behind a proxy all clients share one bucket, so rate-limit at the proxy |

## Measured results (test set, n=4000, default rate 10.1%, seed 42; from `docs/report.json`)

95% percentile-bootstrap CIs (1000 resamples of the test set). Same test set for both models; the model was fit on train only, threshold chosen on validation only.

| Metric | Logistic baseline | XGBoost (tuned) |
|---|---|---|
| PR-AUC | 0.282 [0.239, 0.330] | 0.264 [0.225, 0.309] |
| ROC-AUC | 0.733 | 0.729 |
| Brier | 0.083 [0.077, 0.090] | 0.084 [0.077, 0.091] |
| Recall @ precision >= 0.30 | 0.305 [0.163, 0.452] | 0.291 [0.153, 0.401] |
| Cost / decision (FN=8, FP=1) | 0.574 [0.531, 0.621] | 0.588 [0.535, 0.641] |

Reference policies (cost/decision): approve everyone 0.812, decline everyone 0.899. At the chosen threshold (0.13) XGBoost declines ~26% of applicants and catches 53% of defaulters (precision 21%).

**Honest reading:** XGBoost did **not** beat the logistic baseline - the CIs overlap heavily and the baseline's point estimates are marginally better. That is expected: the synthetic labels come from a (noisy) logistic function, so a linear model is close to the ceiling. On real tabular data boosted trees often win; here they cannot, and I did not tune until they did. The ~0.73 ROC-AUC is plausibly near the ceiling set by the generator's noise term, but no oracle (true-logit) score is computed in this repo, so that is an expectation, not a measured bound.

- **Out-of-time split (leakage-free)**: train months 0-23, validate/threshold 24-29, test 30-35 (n=3257). Hyperparameters are tuned by Optuna on months 0-23 **only**, so nothing from the test months reaches tuning, fitting or the threshold. Result: PR-AUC 0.302 [0.261, 0.351], ROC-AUC 0.731, Brier 0.096 [0.088, 0.103], cost/decision 0.632 vs 0.956 (approve all) and 0.881 (decline all). Brier is higher than on the random split because the generator drifts and the threshold chosen on older months fits the later ones less well.
  - **Old vs new:** the earlier protocol reused the hyperparameters tuned by CV on the random split (whose folds included months 30-35) and reported PR-AUC 0.297 [0.257, 0.347], Brier 0.096. The clean protocol gives 0.302 vs 0.297: a +0.005 difference that is far inside the bootstrap CIs, so the earlier leakage had no measurable effect on this synthetic data. The old number is still in `report.json` as `time_split_test_reused_params` for comparison. Tuned params differ (clean: `max_depth` 2, `n_estimators` 300, `learning_rate` 0.044); with 15 trials and a flat optimum, this is within search noise rather than evidence of a better model.
- **Calibration:** reliability curve in `docs/calibration_curve.png`; predictions track observed rates reasonably (e.g. top decile predicted 0.27 vs observed 0.30), Brier 0.084. No post-hoc calibrator is applied.
- **Slice metrics (age band, test):** TPR 0.65 (<30), 0.52 (30-49), 0.45 (50+); selection-rate ratio min/max = 0.60; TPR gap 0.20. The model uses age, so this gap is visible and not corrected. See the model card.
- **Permutation importance (val, PR-AUC drop):** prior_delinquencies 0.102, credit_utilization 0.099, loan_amount 0.072; the rest <= 0.022. This matches the generator's true drivers, which is a sanity check that the pipeline learned the planted signal.
- Test coverage: 98% line coverage of `src/mlp` (pytest-cov, 99 tests; run on Python 3.12 and 3.13).

## Layout

```
src/mlp/  config  data(schema, generator, splits)  modeling  metrics  threshold  fairness
          explain  train(Optuna+MLflow)  registry  api  serve  drift
tests/    schema, leakage, determinism, metrics, drift, API contract, served==offline
docs/     MODEL_CARD.md  DECISIONS.md  INTERVIEW_NOTES.md  report.json  calibration_curve.png
```

## Limitations

- Synthetic data; metrics are not transferable. No real-world validity, no regulatory fairness analysis, no adverse-action/explainability workflow a real lender needs.
- **UNVERIFIED:** the Dockerfile has never been built (no Docker daemon in the authoring sandbox) and the CI workflow has not run on GitHub. What was verified: the base-image digest and action SHAs were resolved from the registry/GitHub, and `requirements-runtime.lock` installs with `--require-hashes` in a fresh venv where `import mlp.api` works. The image binds 0.0.0.0, so it refuses to start without `MLP_API_KEY` (or `MLP_AUTH_DISABLED=true`).
- Python >= 3.12 is required: the pinned numpy 2.5.5 does not support 3.11. The suite was run on 3.12 and 3.13.
- The API is single-record with in-memory counters that reset on restart. It has a body cap, an optional shared API key (one key, no rotation or per-user identity) and a per-process rate limiter (not shared across workers/replicas); it is a demo, not a production-hardened service.
- MLflow runs on local sqlite + filesystem; absolute artifact paths mean training and serving must run from the same path (hence the Docker build trains in-image).
- Model count is tiny (15 Optuna trials) by design (fixed budget); more trials would not change the conclusion on this data.
- Drift is checked per feature marginally (PSI/KS); it does not detect label drift or joint-distribution shifts, and the PSI cut-offs (0.10/0.25) are conventions.
- Bootstrap CIs capture test-sampling noise only, not variance from retraining or tuning.

## What I would do next

Real data with a time-ordered backtest; paired bootstrap or repeated CV for baseline-vs-XGBoost; monotonic constraints and reason codes; isotonic calibration if calibration matters; scheduled drift job with alerting; model promotion gate comparing challenger vs champion; load tests and auth on the API.

License: MIT.
