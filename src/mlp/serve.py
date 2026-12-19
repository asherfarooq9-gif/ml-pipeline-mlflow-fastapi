"""``python -m mlp.serve`` - run the API with uvicorn."""

import os

import uvicorn

from mlp.api import create_app


def main() -> None:
    """Bind to loopback by default; the Docker image sets MLP_HOST=0.0.0.0 explicitly."""
    host = os.environ.get("MLP_HOST", "127.0.0.1")
    port = int(os.environ.get("MLP_PORT", "8000"))
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()
