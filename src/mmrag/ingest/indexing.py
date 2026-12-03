"""Every approach: ingest PDFs into the corpus and the vector index, with checkpoints.

Stages run in this order, each storing its work before the next call, so a rate limit on the
LLM never holds back work that needs no LLM: text chunks (shared), figure images (the full
approach), then figure descriptions (the hybrid approach).
"""

import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from mmrag.core.errors import (
    REBUILD_ADVICE,
    IndexMismatchError,
    IndexNotBuiltError,
    ProviderRequestError,
)
from mmrag.core.hashing import sha256_text
from mmrag.core.schemas import (
    APPROACHES,
    Approach,
    Corpus,
    Description,
    Document,
    Figure,
    ImageInput,
    RecordKind,
    StoredRecord,
    Vector,
    VectorRecord,
)
from mmrag.core.services import Services, require_multimodal
from mmrag.ingest.corpus import (
    all_chunks,
    all_figures,
    build_document,
    check_chunking,
    check_pdf_limits,
    empty_corpus,
    file_sha256,
    find_document,
    make_doc_id,
    merge_document,
)
from mmrag.ingest.figure_descriptions import (
    check_description_model,
    describe_figure,
    find_description,
    refused_image_hashes,
)

logger = logging.getLogger(__name__)

# Each checkpoint is meant to be one provider request, so a stop never throws away a finished
# request. These stay within the default embedder's per-request limits (20 texts and 24,000
# characters including its document prefix; 6 images and 14,000,000 bytes); a provider with
# smaller limits splits a checkpoint, and a stop inside it repeats the part already sent.
TEXTS_PER_CHECKPOINT = 20
CHECKPOINT_TEXT_CHARS = 20_000
IMAGES_PER_CHECKPOINT = 6
CHECKPOINT_IMAGE_BYTES = 14_000_000


@dataclass(frozen=True, slots=True)
class DocumentSummary:
    """What ingest found in one PDF."""

    doc_id: str
    pages: int
    chunks: int
    figures: int
    skipped_images: int
    downscaled_images: int
    reused: bool  # already in the corpus with intact figure files; not read again


@dataclass(frozen=True, slots=True)
class IngestSummary:
    """What one ingest run stored and paid for."""

    documents: tuple[DocumentSummary, ...]
    records_added: Mapping[RecordKind, int]
    embedding_batches: int  # embedder calls; a provider may split one into several requests
    description_calls: int  # LLM requests made in this run, refusals included
    descriptions_cached: int
    refused_figures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Wanted:
    record_id: str
    reference_id: str
    content_sha256: str


@dataclass
class _Progress:
    records_added: Counter[RecordKind] = field(default_factory=Counter)
    embedding_batches: int = 0
    description_calls: int = 0
    descriptions_cached: int = 0
    refused_figures: list[str] = field(default_factory=list)


def ingest(services: Services, pdf_paths: Sequence[Path], approach: Approach) -> IngestSummary:
    """Index the PDFs for the approach; finished calls are never repeated on a re-run."""
    corpus, documents = _load_documents(services, pdf_paths)
    if approach in ("hybrid", "combined"):
        # A changed LLM or prompt is caught before anything is paid for, text included.
        check_description_model(
            services.store.stored(), services.workspace.load_descriptions(), services.llm.model_id
        )
    progress = _Progress()
    _log_plan(services, corpus, approach)
    _index_text_chunks(services, corpus, progress)
    if approach in ("full", "combined"):
        _index_figure_images(services, corpus, progress)
    if approach in ("hybrid", "combined"):
        _index_figure_descriptions(services, corpus, progress)
    return IngestSummary(
        documents=tuple(documents),
        records_added=dict(progress.records_added),
        embedding_batches=progress.embedding_batches,
        description_calls=progress.description_calls,
        descriptions_cached=progress.descriptions_cached,
        refused_figures=tuple(progress.refused_figures),
    )


def _summary(document: Document, *, reused: bool) -> DocumentSummary:
    return DocumentSummary(
        doc_id=document.doc_id,
        pages=document.page_count,
        chunks=len(document.chunks),
        figures=len(document.figures),
        skipped_images=document.skipped_images,
        downscaled_images=document.downscaled_images,
        reused=reused,
    )


def _load_documents(
    services: Services, pdf_paths: Sequence[Path]
) -> tuple[Corpus, list[DocumentSummary]]:
    workspace = services.workspace
    corpus = workspace.load_corpus() or empty_corpus()
    check_chunking(corpus)
    summaries: list[DocumentSummary] = []
    for path in pdf_paths:
        check_pdf_limits(path)
        sha256 = file_sha256(path)
        known = find_document(corpus, make_doc_id(path))
        if (
            known is not None
            and known.sha256 == sha256
            and all(workspace.figure_is_intact(figure) for figure in known.figures)
        ):
            summaries.append(_summary(known, reused=True))
            continue
        built = build_document(path, services.extractor.extract(path), sha256)
        corpus = merge_document(corpus, built.document)
        for figure in built.document.figures:
            workspace.write_figure(figure, built.figure_pngs[figure.figure_id])
        workspace.save_corpus(corpus)
        if not built.document.chunks:
            logger.warning("document_has_no_text", extra={"doc_id": built.document.doc_id})
        summaries.append(_summary(built.document, reused=False))
    return corpus, summaries


def _text_wanted(corpus: Corpus) -> list[_Wanted]:
    return [
        _Wanted(f"text:{chunk.chunk_id}", chunk.chunk_id, sha256_text(chunk.text))
        for chunk in all_chunks(corpus)
    ]


def _image_wanted(corpus: Corpus) -> list[_Wanted]:
    return [
        _Wanted(f"image:{figure.figure_id}", figure.figure_id, figure.png_sha256)
        for figure in all_figures(corpus)
    ]


def _log_plan(services: Services, corpus: Corpus, approach: Approach) -> None:
    stored = services.store.stored()
    figures = all_figures(corpus)
    texts = sum(1 for wanted in _text_wanted(corpus) if wanted.record_id not in stored)
    images = 0
    descriptions = 0
    description_records = 0
    if approach in ("full", "combined"):
        images = sum(1 for wanted in _image_wanted(corpus) if wanted.record_id not in stored)
    if approach in ("hybrid", "combined"):
        cache = services.workspace.load_descriptions()
        model_id = services.llm.model_id
        descriptions = sum(
            1 for f in figures if find_description(cache, f.png_sha256, model_id) is None
        )
        description_records = sum(
            1 for f in figures if f"image_description:{f.figure_id}" not in stored
        )
    batches = (
        math.ceil(texts / TEXTS_PER_CHECKPOINT)
        + math.ceil(images / IMAGES_PER_CHECKPOINT)
        + math.ceil(description_records / TEXTS_PER_CHECKPOINT)
    )
    logger.info(
        "ingest_planned",
        extra={
            "documents": len(corpus.documents),
            "chunks": len(all_chunks(corpus)),
            "figures": len(figures),
            "pending_text_records": texts,
            "pending_image_records": images,
            "pending_descriptions": descriptions,
            "embedding_batches": batches,
        },
    )


def _pending(stored: Mapping[str, StoredRecord], wanted: Sequence[_Wanted]) -> list[_Wanted]:
    """The wanted records not stored yet; a stored record with other content is an error."""
    pending: list[_Wanted] = []
    for item in wanted:
        known = stored.get(item.record_id)
        if known is None:
            pending.append(item)
        elif known.content_sha256 != item.content_sha256:
            raise IndexMismatchError(
                f"The content of {item.record_id} changed since it was indexed. {REBUILD_ADVICE}"
            )
    return pending


def _store_batch(
    services: Services, kind: RecordKind, batch: Sequence[_Wanted], vectors: Sequence[Vector]
) -> None:
    records = [
        VectorRecord(item.record_id, kind, item.reference_id, item.content_sha256, vector)
        for item, vector in zip(batch, vectors, strict=True)
    ]
    services.store.add(records)


def _index_text_chunks(services: Services, corpus: Corpus, progress: _Progress) -> None:
    texts = {chunk.chunk_id: chunk.text for chunk in all_chunks(corpus)}
    pending = _pending(services.store.stored(), _text_wanted(corpus))
    _embed_texts(services, "text", [(item, texts[item.reference_id]) for item in pending], progress)


def _embed_texts(
    services: Services,
    kind: RecordKind,
    items: Sequence[tuple[_Wanted, str]],
    progress: _Progress,
) -> None:
    done = 0
    for batch in _text_checkpoints(items):
        vectors = services.embedder.embed_documents([text for _, text in batch])
        progress.embedding_batches += 1
        _store_batch(services, kind, [item for item, _ in batch], vectors)
        progress.records_added[kind] += len(batch)
        done += len(batch)
        logger.info(
            "embedding_batch_stored",
            extra={"record_kind": kind, "done": done, "total": len(items)},
        )


def _text_checkpoints(items: Sequence[tuple[_Wanted, str]]) -> list[list[tuple[_Wanted, str]]]:
    """Groups in order within TEXTS_PER_CHECKPOINT texts and CHECKPOINT_TEXT_CHARS."""
    batches: list[list[tuple[_Wanted, str]]] = []
    current: list[tuple[_Wanted, str]] = []
    size = 0
    for item in items:
        length = len(item[1])
        if current and (
            len(current) == TEXTS_PER_CHECKPOINT or size + length > CHECKPOINT_TEXT_CHARS
        ):
            batches.append(current)
            current, size = [], 0
        current.append(item)
        size += length
    if current:
        batches.append(current)
    return batches


def _index_figure_images(services: Services, corpus: Corpus, progress: _Progress) -> None:
    """The full approach's figure vectors: each figure image embedded as it is."""
    require_multimodal(services.embedder)
    figures = {figure.figure_id: figure for figure in all_figures(corpus)}
    pending = _pending(services.store.stored(), _image_wanted(corpus))
    batch: list[tuple[_Wanted, bytes]] = []
    size = 0
    for item in pending:
        png = services.workspace.read_figure(figures[item.reference_id])
        if batch and (
            len(batch) == IMAGES_PER_CHECKPOINT or size + len(png) > CHECKPOINT_IMAGE_BYTES
        ):
            _embed_image_batch(services, batch, progress, len(pending))
            batch, size = [], 0
        batch.append((item, png))
        size += len(png)
    if batch:
        _embed_image_batch(services, batch, progress, len(pending))


def _embed_image_batch(
    services: Services, batch: Sequence[tuple[_Wanted, bytes]], progress: _Progress, total: int
) -> None:
    embedder = require_multimodal(services.embedder)
    try:
        vectors = embedder.embed_images([ImageInput(png, "image/png") for _, png in batch])
    except ProviderRequestError as error:
        ids = ", ".join(item.reference_id for item, _ in batch)
        raise ProviderRequestError(f"{error} Figures in this request: {ids}.") from error
    progress.embedding_batches += 1
    _store_batch(services, "image", [item for item, _ in batch], vectors)
    progress.records_added["image"] += len(batch)
    logger.info(
        "embedding_batch_stored",
        extra={"record_kind": "image", "done": progress.records_added["image"], "total": total},
    )


def _index_figure_descriptions(services: Services, corpus: Corpus, progress: _Progress) -> None:
    """The hybrid approach's figure vectors: an LLM description of each figure, embedded."""
    cache = services.workspace.load_descriptions()
    figures = all_figures(corpus)
    to_describe = [
        f for f in figures if find_description(cache, f.png_sha256, services.llm.model_id) is None
    ]
    wanted: list[tuple[_Wanted, str]] = []
    for figure in figures:
        entry = find_description(cache, figure.png_sha256, services.llm.model_id)
        if entry is None:
            entry = _describe(services, figure, (progress.description_calls, len(to_describe)))
            cache.append(entry)
            services.workspace.save_descriptions(cache)
            progress.description_calls += 1
        else:
            progress.descriptions_cached += 1
        if entry.status == "refused" or entry.text is None:
            progress.refused_figures.append(figure.figure_id)
            continue
        item = _Wanted(
            f"image_description:{figure.figure_id}", figure.figure_id, sha256_text(entry.text)
        )
        wanted.append((item, entry.text))
    pending_ids = {
        item.record_id for item in _pending(services.store.stored(), [w for w, _ in wanted])
    }
    pending = [(item, text) for item, text in wanted if item.record_id in pending_ids]
    _embed_texts(services, "image_description", pending, progress)


def _describe(services: Services, figure: Figure, position: tuple[int, int]) -> Description:
    done, total = position
    logger.info(
        "figure_description_started",
        extra={"figure_id": figure.figure_id, "done": done, "total": total},
    )
    png = services.workspace.read_figure(figure)
    try:
        entry = describe_figure(services.llm, png, figure.png_sha256)
    except ProviderRequestError as error:
        raise ProviderRequestError(f"{error} Figure: {figure.figure_id}.") from error
    logger.info("figure_described", extra={"figure_id": figure.figure_id, "status": entry.status})
    return entry


def required_record_ids(
    corpus: Corpus, approach: Approach, refused: frozenset[str]
) -> frozenset[str]:
    """Every record the approach needs; refused figures have no description record."""
    ids = {f"text:{chunk.chunk_id}" for chunk in all_chunks(corpus)}
    for figure in all_figures(corpus):
        if approach in ("full", "combined"):
            ids.add(f"image:{figure.figure_id}")
        if approach in ("hybrid", "combined") and figure.png_sha256 not in refused:
            ids.add(f"image_description:{figure.figure_id}")
    return frozenset(ids)


def _missing(services: Services, corpus: Corpus, approach: Approach) -> frozenset[str]:
    refused = refused_image_hashes(services.workspace.load_descriptions())
    return required_record_ids(corpus, approach, refused) - set(services.store.stored())


def ensure_indexed(services: Services, corpus: Corpus, approach: Approach) -> None:
    """Raise IndexNotBuiltError naming what is missing and the command that adds it."""
    missing = _missing(services, corpus, approach)
    if not missing:
        return
    counts = Counter(record_id.split(":", 1)[0] for record_id in missing)
    described = ", ".join(f"{count} {kind}" for kind, count in sorted(counts.items()))
    names = ", ".join(document.file_name for document in corpus.documents)
    raise IndexNotBuiltError(
        f"The {approach} approach is not fully indexed: missing {described} records. "
        f"Run: mmrag ingest PDF [PDF ...] --approach {approach}, giving the paths of: {names}."
    )


def indexed_approaches(services: Services, corpus: Corpus) -> frozenset[Approach]:
    """The approaches whose records are all stored (none for an empty corpus)."""
    if not corpus.documents:
        return frozenset()
    return frozenset(a for a in APPROACHES if not _missing(services, corpus, a))
