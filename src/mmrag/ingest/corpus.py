"""Shared by every approach: documents, chunks and figures with deterministic ids."""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from mmrag.core.errors import REBUILD_ADVICE, IndexMismatchError, PdfError
from mmrag.core.hashing import sha256_bytes
from mmrag.core.schemas import Chunk, Corpus, Document, ExtractedDocument, Figure
from mmrag.ingest.chunking import CHUNK_OVERLAP, CHUNK_SIZE, split_page_text

MAX_PDF_BYTES = 200 * 1024 * 1024
_READ_BLOCK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class BuiltDocument:
    """A document and the PNG bytes of its figures, by figure id."""

    document: Document
    figure_pngs: Mapping[str, bytes]


def make_doc_id(path: Path) -> str:
    """The file name without extension, lower-cased, runs of other characters as one hyphen."""
    doc_id = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    if not doc_id:
        raise PdfError(
            f"Cannot derive a document id from {path.name}; "
            "rename the file to contain letters or digits."
        )
    return doc_id


def file_sha256(path: Path) -> str:
    """SHA-256 of the file's bytes, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_READ_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def check_pdf_limits(path: Path) -> None:
    """Refuse a missing file or one larger than MAX_PDF_BYTES before reading it."""
    if not path.is_file():
        raise PdfError(f"Cannot open {path}: there is no file at this path.")
    size = path.stat().st_size
    if size > MAX_PDF_BYTES:
        raise PdfError(f"{path} has {size} bytes; the limit is {MAX_PDF_BYTES}.")


def build_document(path: Path, extracted: ExtractedDocument, sha256: str) -> BuiltDocument:
    """Give the extracted pages their chunk and figure ids."""
    doc_id = make_doc_id(path)
    chunks: list[Chunk] = []
    figures: list[Figure] = []
    pngs: dict[str, bytes] = {}
    for page in extracted.pages:
        for number, text in enumerate(split_page_text(page.text), start=1):
            chunks.append(Chunk(f"{doc_id}:p{page.number}:c{number}", doc_id, page.number, text))
        for extracted_figure in page.figures:
            figure_id = f"{doc_id}:p{page.number}:f{extracted_figure.index}"
            figures.append(
                Figure(
                    figure_id=figure_id,
                    doc_id=doc_id,
                    page=page.number,
                    index=extracted_figure.index,
                    bbox=extracted_figure.bbox,
                    width_px=extracted_figure.width_px,
                    height_px=extracted_figure.height_px,
                    png_sha256=sha256_bytes(extracted_figure.png),
                )
            )
            pngs[figure_id] = extracted_figure.png
    document = Document(
        doc_id=doc_id,
        file_name=path.name,
        sha256=sha256,
        page_count=extracted.page_count,
        chunks=tuple(chunks),
        figures=tuple(figures),
        skipped_images=sum(page.skipped_images for page in extracted.pages),
        downscaled_images=sum(page.downscaled_images for page in extracted.pages),
    )
    return BuiltDocument(document=document, figure_pngs=pngs)


def empty_corpus() -> Corpus:
    """A corpus with no documents, made with the current chunking."""
    return Corpus(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, documents=())


def find_document(corpus: Corpus, doc_id: str) -> Document | None:
    """The document with that id, if any."""
    return next((document for document in corpus.documents if document.doc_id == doc_id), None)


def merge_document(corpus: Corpus, document: Document) -> Corpus:
    """Add the document, or replace an identical one; refuse anything that would mix versions."""
    for stored in corpus.documents:
        if stored.doc_id != document.doc_id and stored.sha256 == document.sha256:
            raise IndexMismatchError(
                f"{document.file_name} is the same file as {stored.file_name}, which is already "
                f"ingested. Ingest it under one name only. {REBUILD_ADVICE}"
            )
    stored_document = find_document(corpus, document.doc_id)
    if stored_document is None:
        return Corpus(corpus.chunk_size, corpus.chunk_overlap, (*corpus.documents, document))
    if stored_document.sha256 != document.sha256:
        raise IndexMismatchError(
            f"{document.file_name} changed since it was ingested. {REBUILD_ADVICE}"
        )
    changed = _changed_figure_ids(stored_document, document)
    if changed:
        raise IndexMismatchError(
            f"{document.file_name}: the re-rendered figures {', '.join(changed)} differ from the "
            "indexed ones, so the PDF renderer changed (a pypdfium2 or Pillow upgrade?). "
            f"{REBUILD_ADVICE} Rebuilding describes those figures again."
        )
    documents = tuple(
        document if stored.doc_id == document.doc_id else stored for stored in corpus.documents
    )
    return Corpus(corpus.chunk_size, corpus.chunk_overlap, documents)


def _changed_figure_ids(stored: Document, new: Document) -> list[str]:
    stored_hashes = {figure.figure_id: figure.png_sha256 for figure in stored.figures}
    new_hashes = {figure.figure_id: figure.png_sha256 for figure in new.figures}
    return sorted(
        figure_id
        for figure_id in stored_hashes.keys() | new_hashes.keys()
        if stored_hashes.get(figure_id) != new_hashes.get(figure_id)
    )


def chunks_by_id(corpus: Corpus) -> dict[str, Chunk]:
    """Every chunk of the corpus by id."""
    return {chunk.chunk_id: chunk for chunk in all_chunks(corpus)}


def figures_by_id(corpus: Corpus) -> dict[str, Figure]:
    """Every figure of the corpus by id."""
    return {figure.figure_id: figure for figure in all_figures(corpus)}


def all_chunks(corpus: Corpus) -> list[Chunk]:
    """Every chunk in document, page and chunk order."""
    return [chunk for document in corpus.documents for chunk in document.chunks]


def all_figures(corpus: Corpus) -> list[Figure]:
    """Every figure in document, page and figure order."""
    return [figure for document in corpus.documents for figure in document.figures]


def check_chunking(corpus: Corpus) -> None:
    """Refuse a corpus that was chunked with other constants."""
    if (corpus.chunk_size, corpus.chunk_overlap) != (CHUNK_SIZE, CHUNK_OVERLAP):
        raise IndexMismatchError(
            f"The corpus was chunked with size {corpus.chunk_size} and overlap "
            f"{corpus.chunk_overlap}, but the code now uses {CHUNK_SIZE} and {CHUNK_OVERLAP}. "
            f"{REBUILD_ADVICE}"
        )
