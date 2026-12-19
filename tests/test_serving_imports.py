import subprocess
import sys


def test_api_import_excludes_training_dependencies():
    """The serving process must not load optuna or matplotlib (smaller attack surface/image)."""
    code = (
        "import sys, mlp.api;"
        "bad = [m for m in ('optuna', 'matplotlib') if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)  # noqa: S603
    assert r.returncode == 0, r.stderr


def test_train_still_exposes_threshold_tag():
    from mlp import train

    assert train.THRESHOLD_TAG == "decision_threshold"
