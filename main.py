"""Command-line entry point for the City Hotel ML project."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys

from src.application.commands import register_commands


__version__ = "0.2.0"


def build_parser() -> argparse.ArgumentParser:
    """Build and return the project command-line parser."""
    parser = argparse.ArgumentParser(description="City Hotel booking-demand ML application.")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    register_commands(parser.add_subparsers(dest="command", metavar="COMMAND"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch the requested workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "handler"):
        parser.print_help()
        return 0

    try:
        return args.handler(args)
    except (OSError, ValueError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
