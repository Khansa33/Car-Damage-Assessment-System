"""
run.py
------
Application entry point for local development.

Usage:
    python run.py
    python run.py --host 0.0.0.0 --port 5001
"""

from __future__ import annotations

import argparse

from app import create_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Car Damage Assessment Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    app = create_app()
    app.run(host=args.host, port=args.port)
