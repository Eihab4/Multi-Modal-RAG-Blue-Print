"""Command line entry point and composition root: the only module that prints."""

import argparse
from collections.abc import Sequence

from mmrag import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser; each command adds its own sub-parser."""
    parser = argparse.ArgumentParser(
        prog="mmrag",
        description="Index PDFs and answer questions with hybrid, full or combined multimodal RAG.",
    )
    parser.add_argument("--version", action="version", version=f"mmrag {__version__}")
    parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    build_parser().parse_args(argv)
    return 0
