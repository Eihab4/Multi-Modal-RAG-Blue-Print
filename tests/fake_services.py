"""Services built from the test fakes, and small PDFs to ingest."""

import json
from pathlib import Path

from fakes import FakeEmbedder, RecordingLLM
from pdf_builder import BLUE, RED, PdfPageSpec, show_text, text_and_image_page, write_pdf

from mmrag.core.interfaces import MultimodalLLM, PdfExtractor, TextEmbedder
from mmrag.core.services import Services
from mmrag.core.workspace import Workspace
from mmrag.ingest.pdfium_extractor import PdfiumExtractor
from mmrag.stores.numpy_store import NumpyVectorStore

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


def one_figure_pdf(path: Path) -> Path:
    """One page with one line of text and one red figure."""
    return write_pdf(path, [text_and_image_page(PAGE_ONE, RED)])


TEXT_QUESTION: dict[str, object] = {
    "id": "t1",
    "question": "What moves the dust to the collector?",
    "needs": "text",
    "pages": ["doc:p1"],
    "evidence_strings": ["red pump moves the dust"],
    "relevant_figure_ids": [],
    "figure_kind": None,
    "evidence_type": None,
    "reference_answer": "The red pump.",
}
FIGURE_QUESTION: dict[str, object] = {
    "id": "f1",
    "question": "Which colour is the square in the figure?",
    "needs": "figure",
    "pages": ["doc:p1"],
    "evidence_strings": [],
    "relevant_figure_ids": ["doc:p1:f1"],
    "figure_kind": "diagram",
    "evidence_type": "visual",
    "reference_answer": "Red.",
}


def write_question_file(path: Path, questions: list[dict[str, object]]) -> Path:
    """A question file in format version 1."""
    path.write_text(
        json.dumps({"format_version": 1, "questions": questions}, indent=2), encoding="utf-8"
    )
    return path
