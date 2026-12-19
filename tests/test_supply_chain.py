import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_TOOLS = {"pytest", "ruff", "mypy", "bandit", "pip-audit", "httpx", "pytest-cov"}


def test_actions_are_pinned_to_full_commit_shas_with_version_comment():
    uses = re.findall(
        r"^\s*-?\s*uses:\s*(\S+)(.*)$", (ROOT / ".github/workflows/ci.yml").read_text(), re.M
    )
    assert uses
    for ref, rest in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), ref
        assert re.search(r"#\s*v\d", rest), f"missing '# vX.Y.Z' comment for {ref}"


def test_ci_matrix_covers_supported_pythons():
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    for v in ("3.11", "3.12", "3.13"):
        assert f'"{v}"' in text


def test_dockerfile_pins_base_digest_and_installs_hashed_runtime_lock():
    text = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^FROM python:3\.13-slim@sha256:[0-9a-f]{64}$", text, re.M)
    assert "--require-hashes -r requirements-runtime.lock" in text
    assert "requirements.txt" not in text


def test_runtime_lock_is_hashed_and_has_no_dev_tools():
    lock = (ROOT / "requirements-runtime.lock").read_text()
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==\S+ \\$", lock, re.M)
    assert len(pins) > 20
    assert not DEV_TOOLS & {p.lower() for p in pins}
    # every pinned requirement carries at least one hash
    for block in re.split(r"\n(?=[A-Za-z0-9_.-]+==)", lock)[1:]:
        assert "--hash=sha256:" in block, block.splitlines()[0]
    # top-level runtime pins are all present in the lock
    for line in (ROOT / "requirements.txt").read_text().split():
        assert f"{line}" in lock, line
