"""Run the API: `uv run python -m assistant [--host HOST] [--port PORT]`."""

import argparse

import uvicorn

from assistant.api.main import create_app
from assistant.logging import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the assistant API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    configure_logging()
    # log_config=None keeps uvicorn's own logs on our JSON handler; the request
    # middleware writes the access line, so uvicorn's is turned off.
    uvicorn.run(create_app(), host=args.host, port=args.port, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
