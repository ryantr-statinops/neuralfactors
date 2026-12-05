"""Start the FastAPI serving endpoint from a serialized AlphaEngine artifact bundle."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from application.api.app import create_app_from_artifact


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for serving the AlphaEngine FastAPI app."""
    parser = argparse.ArgumentParser(description="Serve NeuralFactor FastAPI endpoint.")
    parser.add_argument("--artifact-dir", required=True, help="Path to saved artifact bundle.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Launch uvicorn with the configured AlphaEngine FastAPI app."""
    import uvicorn

    args = build_parser().parse_args(argv)
    app = create_app_from_artifact(args.artifact_dir, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
