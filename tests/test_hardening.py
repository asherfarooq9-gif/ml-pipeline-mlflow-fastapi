import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mlp.api import create_app
from mlp.config import Settings
from mlp.security import TokenBucket, is_loopback, keys_match
from test_api import VALID

KEY = "k" * 32


def _settings(trained, **kw):
    base, _ = trained
    return base.model_copy(update=kw)


def _client(trained, **kw):
    return TestClient(create_app(_settings(trained, **kw)))


def test_oversized_body_rejected_by_content_length(trained):
    with _client(trained, max_body_bytes=512) as c:
        r = c.post("/predict", content=b"x" * 600, headers={"content-type": "application/json"})
        assert r.status_code == 413
        assert c.post("/predict", json=VALID).status_code == 200  # normal bodies still fine


def test_oversized_chunked_body_rejected_without_content_length(trained):
    def chunks():
        for _ in range(10):
            yield b"x" * 100

    with _client(trained, max_body_bytes=512) as c:
        r = c.post("/predict", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_413_is_counted_as_error(trained):
    with _client(trained, max_body_bytes=512) as c:
        c.post("/predict", content=b"x" * 600)
        assert "http_errors_total 1" in c.get("/metrics").text


def test_no_key_configured_keeps_demo_open_and_docs_on(trained):
    with _client(trained) as c:
        assert c.post("/predict", json=VALID).status_code == 200
        assert c.get("/metrics").status_code == 200
        assert c.get("/docs").status_code == 200


def test_key_required_on_predict_and_metrics(trained):
    from pydantic import SecretStr

    with _client(trained, api_key=SecretStr(KEY)) as c:
        assert c.post("/predict", json=VALID).status_code == 401
        assert c.get("/metrics").status_code == 401
        bad = {"X-API-Key": "wrong"}
        assert c.post("/predict", json=VALID, headers=bad).status_code == 401
        ok = {"X-API-Key": KEY}
        assert c.post("/predict", json=VALID, headers=ok).status_code == 200
        assert c.get("/metrics", headers=ok).status_code == 200
        assert c.get("/health").status_code == 200  # probe stays open for orchestrators


def test_docs_disabled_when_key_set(trained):
    from pydantic import SecretStr

    with _client(trained, api_key=SecretStr(KEY)) as c:
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert c.get(path).status_code == 404


def test_rate_limit_returns_429_with_retry_after(trained):
    with _client(trained, rate_burst=3, rate_limit_per_minute=1.0) as c:
        codes = [c.post("/predict", json=VALID).status_code for _ in range(5)]
        r = c.post("/predict", json=VALID)
    assert codes[:3] == [200, 200, 200] and set(codes[3:]) == {429}
    assert int(r.headers["retry-after"]) >= 1


def test_wrong_keys_are_throttled_too(trained):
    from pydantic import SecretStr

    with _client(trained, api_key=SecretStr(KEY), rate_burst=2, rate_limit_per_minute=1.0) as c:
        codes = [c.get("/metrics", headers={"X-API-Key": "nope"}).status_code for _ in range(4)]
    assert codes == [401, 401, 429, 429]


def test_token_bucket_refills_and_isolates_clients():
    now = [0.0]
    b = TokenBucket(rate_per_minute=60, burst=2, clock=lambda: now[0])
    assert [b.allow("a")[0] for _ in range(3)] == [True, True, False]
    assert b.allow("b")[0] is True  # separate bucket
    now[0] = 1.0  # one token per second
    assert b.allow("a")[0] is True and b.allow("a")[0] is False


def test_token_bucket_memory_is_bounded(monkeypatch):
    import mlp.security as sec

    monkeypatch.setattr(sec, "MAX_TRACKED_CLIENTS", 5)
    b = TokenBucket(60, 1)
    for i in range(50):
        b.allow(str(i))
    assert len(b._state) == 5


def test_keys_match_constant_time_helper():
    assert keys_match("abc", "abc") and not keys_match("abd", "abc") and not keys_match(None, "a")
    assert keys_match("é" * 20, "é" * 20)  # non-ASCII is fine


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("::1", True),
        ("localhost", True),
        ("0.0.0.0", False),  # noqa: S104
        ("10.0.0.5", False),
    ],
)
def test_is_loopback(host, expected):
    assert is_loopback(host) is expected


def test_short_or_blank_key_handling():
    with pytest.raises(ValidationError):
        Settings(api_key="short")
    assert Settings(api_key="").api_key is None


def test_serve_refuses_public_bind_without_key(monkeypatch):
    import mlp.serve as serve

    monkeypatch.setenv("MLP_HOST", "0.0.0.0")  # noqa: S104
    monkeypatch.delenv("MLP_API_KEY", raising=False)
    monkeypatch.delenv("MLP_AUTH_DISABLED", raising=False)
    monkeypatch.setattr(serve.uvicorn, "run", lambda *a, **k: pytest.fail("must not start"))
    with pytest.raises(SystemExit, match="MLP_API_KEY"):
        serve.main()


@pytest.mark.parametrize("env", [{"MLP_API_KEY": KEY}, {"MLP_AUTH_DISABLED": "true"}])
def test_serve_allows_public_bind_with_key_or_explicit_opt_out(monkeypatch, env):
    import mlp.serve as serve

    monkeypatch.setenv("MLP_HOST", "0.0.0.0")  # noqa: S104
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    calls = {}
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, host, port: calls.update(host=host))
    monkeypatch.setattr(serve, "create_app", lambda *_a: object())
    serve.main()
    assert calls == {"host": "0.0.0.0"}  # noqa: S104


def test_malformed_json_cannot_bypass_key_or_rate_limit(trained):
    from pydantic import SecretStr

    bad = {"content-type": "application/json"}
    with _client(trained, api_key=SecretStr(KEY)) as c:
        assert c.post("/predict", content=b"{bad", headers=bad).status_code == 401
    with _client(trained, rate_burst=2, rate_limit_per_minute=1.0) as c:
        codes = [c.post("/predict", content=b"{bad", headers=bad).status_code for _ in range(4)]
    assert codes == [422, 422, 429, 429]


def test_bad_key_flood_does_not_starve_valid_key_holders(trained):
    from pydantic import SecretStr

    with _client(trained, api_key=SecretStr(KEY), rate_burst=5, rate_limit_per_minute=60) as c:
        flood = [c.get("/metrics", headers={"X-API-Key": "nope"}).status_code for _ in range(30)]
        assert 429 in flood
        ok = {"X-API-Key": KEY}
        assert c.post("/predict", json=VALID, headers=ok).status_code == 200


def test_key_whitespace_is_stripped_and_whitespace_only_rejected():
    assert Settings(api_key="  " + KEY + "\n").api_key.get_secret_value() == KEY
    with pytest.raises(ValidationError):
        Settings(api_key=" " * 20)
