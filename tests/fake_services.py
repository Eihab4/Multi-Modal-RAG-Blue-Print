"""Services built from the test fakes, and small PDFs to ingest."""

from pathlib import Path

from fakes import FakeEmbedder, RecordingLLM
from pdf_builder import BLUE, RED, PdfPageSpec, show_text, text_and_image_page, write_pdf

from mmrag.interfaces import MultimodalLLM, PdfExtractor, TextEmbedder
from mmrag.pdf.pdfium_extractor import PdfiumExtractor
from mmrag.services import Services
from mmrag.stores.numpy_store import NumpyVectorStore
from mmrag.workspace import Workspace

PAGE_ONE = "The red pump moves the dust to the collector."
PAGE_TWO = "The blue valve closes the line to the mixing tank."


def make_services(
    root: Path,
    embedder: TextEmbedder | None = None,
    llm: MultimodalLLM | None = None,
    extractor: PdfExtractor | None = None,
) -> Services:
    """Services on a workspace at root; fakes unless given."""
    chosen_embedder = embedder or FakeEmbedder()
    workspace = Workspace(root)
    store = NumpyVectorStore(workspace.index_path, embedding_model_id=chosen_embedder.model_id)
    return Services(
        workspace=workspace,
        embedder=chosen_embedder,
        llm=llm or RecordingLLM(),
        store=store,
        extractor=extractor or PdfiumExtractor(),
    )


def two_page_pdf(path: Path) -> Path:
    """Two pages, each with one line of text and one figure (red, then blue)."""
    return write_pdf(
        path, [text_and_image_page(PAGE_ONE, RED), text_and_image_page(PAGE_TWO, BLUE)]
    )


def text_only_pdf(path: Path, texts: list[str]) -> Path:
    """One page per text, no figures."""
    return write_pdf(path, [PdfPageSpec(content=show_text(text, 72, 700)) for text in texts])
