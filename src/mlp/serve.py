"""``python -m mlp.serve`` - run the API with uvicorn."""

import uvicorn

from mlp.api import create_app
from mlp.config import Settings
from mlp.security import is_loopback


def check_bind_safety(settings: Settings) -> None:
    """Refuse to expose an unauthenticated API on a non-loopback interface by accident."""
    if is_loopback(settings.host) or settings.api_key is not None or settings.auth_disabled:
        return
    raise SystemExit(
        f"Refusing to bind {settings.host}: no MLP_API_KEY is set. Set MLP_API_KEY (>=16 chars), "
        "bind 127.0.0.1, or set MLP_AUTH_DISABLED=true to run unauthenticated on purpose."
    )


def main() -> None:
    """Bind to loopback by default; the Docker image sets MLP_HOST=0.0.0.0 and so needs a key."""
    settings = Settings()
    check_bind_safety(settings)
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
