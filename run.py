#!/usr/bin/env python3
"""Launch the local XENOLITH Observatory server."""

import argparse
import pathlib
from xenolith.server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XENOLITH Observatory locally")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    app_root = pathlib.Path(__file__).resolve().parent
    run_server(host=args.host, port=args.port, app_root=app_root)


if __name__ == "__main__":
    main()
