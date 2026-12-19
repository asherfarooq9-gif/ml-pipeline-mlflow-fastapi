"""Constants shared by training and serving.

Kept dependency-free on purpose: the API process imports this module, and must not pull in
the training stack (optuna, matplotlib) just to read a tag name.
"""

THRESHOLD_TAG = "decision_threshold"
