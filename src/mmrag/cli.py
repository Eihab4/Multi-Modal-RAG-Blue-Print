"""Command line entry point and composition root: the only module that prints."""

import argparse
from collections.abc import Sequence

from mmrag import __version__
from mmrag.config import Settings
from mmrag.pdf.pdfium_extractor import PdfiumExtractor
from mmrag.providers import build_embedder, build_llm
from mmrag.services import Services
from mmrag.stores.numpy_store import NumpyVectorStore
from mmrag.workspace import Workspace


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


def open_services(settings: Settings) -> Services:
    """Build the real providers, the workspace, the vector store and the PDF extractor."""
    workspace = Workspace(settings.data_dir)
    embedder = build_embedder(settings)
    llm = build_llm(settings)
    store = NumpyVectorStore(workspace.index_path, embedding_model_id=embedder.model_id)
    return Services(workspace, embedder, llm, store, PdfiumExtractor())
