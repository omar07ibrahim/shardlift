"""Command-line entry point for ShardLift."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the public command-line parser."""
    parser = argparse.ArgumentParser(
        prog="shardlift",
        description="Crash-consistent sharded-training correctness lab",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0.dev0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    build_parser().parse_args(argv)
    return 0
