import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")


def _run_make_drift(tmp_path, drift_rc: int):
    stub = tmp_path / "py.sh"  # stands in for the venv python: succeeds, except `-m mlp.drift`
    stub.write_text(f'#!/bin/sh\nif [ "$1" = "-m" ]; then exit {drift_rc}; fi\nexit 0\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return subprocess.run(  # noqa: S603
        ["make", "-C", str(ROOT), "drift", f"PY={stub}"],  # noqa: S607
        capture_output=True,
        text=True,
        env={**os.environ},
    )


def test_make_drift_treats_exit_1_as_drift_found(tmp_path):
    r = _run_make_drift(tmp_path, 1)
    assert r.returncode == 0 and "drift flagged" in r.stdout


def test_make_drift_passes_on_exit_0(tmp_path):
    assert _run_make_drift(tmp_path, 0).returncode == 0


@pytest.mark.parametrize("rc", [2, 3, 127])
def test_make_drift_fails_on_any_other_exit_code(tmp_path, rc):
    r = _run_make_drift(tmp_path, rc)
    assert r.returncode != 0 and f"FAILED (exit {rc})" in r.stderr
