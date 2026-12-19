# Interview notes

## 10 likely questions
1. **Why PR-AUC and not accuracy/ROC-AUC?** ~10% defaults: predicting "no default" gives ~90% accuracy. PR-AUC focuses on the positive class; I also report recall at precision 0.30, Brier and a calibration curve.
2. **How did you prevent leakage?** Split first; imputer/scaler/encoder live inside the Pipeline and are fit on train only (`test_leakage_determinism.py` checks the scaler mean equals the train mean, not the full-data mean); Optuna CV only touches train; threshold uses validation; test is used once. `app_month` and `age_band` are not features.
3. **Why did XGBoost not beat logistic regression?** The labels are generated from a logistic function plus noise, so a linear model is near-optimal. CIs overlap (0.264 vs 0.282 PR-AUC). I reported it rather than tuning until it won. On real data the answer may differ.
4. **How did you choose the threshold?** Minimise expected cost on validation with FN=8, FP=1 (config). Result 0.13. Costs are assumptions; change them and the threshold moves (a unit test checks the direction).
5. **What do the confidence intervals mean?** Percentile bootstrap over test rows, 1000 resamples: sampling noise of the test set only, not retraining variance. Recall@precision is very wide ([0.15, 0.40]).
6. **How do you know the served prediction is right?** `test_served_prediction_equals_offline_prediction`: API output equals the registry model offline (1e-9) and an independent refit with the same params/seed (1e-6).
7. **What is the model registry doing for you?** Versioned models, an alias `champion` the API resolves, and the threshold stored as a version tag; promote by moving the alias, roll back by moving it back.
8. **How would you detect drift?** `mlp.drift`: PSI (reference quantile bins; >0.1 warn, >0.25 alert) plus KS for numerics, vs the stored reference sample; exit code 1 on alert. The generator has planted drift in utilization (PSI ~0.2 between early and late months).
9. **What does the fairness check show?** Under-30s get TPR 0.65 vs 0.45 for 50+ and are declined more (35% vs 21%); the model uses age. It is descriptive on small groups, not a certification; real lending needs legal review.
10. **What would break in production?** Training/serving path coupling in MLflow, in-memory counters, single shared API key and per-process rate limit, marginal-only drift, no retraining trigger, untested Docker image (not built in my sandbox).

## 5 things to understand before putting this on your CV
1. The data is synthetic; never quote the metrics as real-world performance.
2. Why the baseline matches/beats XGBoost here and what that says about checking baselines.
3. How leakage is prevented (Pipeline-in-CV, three-way role of splits) - be able to explain each.
4. Threshold-by-cost vs 0.5, and that the costs are assumptions.
5. What bootstrap CIs do and do not capture, and how MLflow registry + alias + threshold tag connect to the API.
