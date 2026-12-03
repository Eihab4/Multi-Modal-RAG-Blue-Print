"""Value types that cross module boundaries."""

from dataclasses import dataclass, field
from typing import Literal

type Vector = list[float]
type ImageMimeType = Literal["image/png", "image/jpeg"]
type RecordKind = Literal["text", "image", "image_description"]
type Approach = Literal["hybrid", "full", "combined"]
APPROACHES: tuple[Approach, ...] = ("hybrid", "full", "combined")
# left, top, right, bottom in points, origin at the top-left corner of the visible page
type BoundingBox = tuple[float, float, float, float]
type DescriptionStatus = Literal["described", "refused"]


@dataclass(frozen=True, slots=True)
class ImageInput:
    """An image sent to a provider."""

    data: bytes = field(repr=False)
    mime_type: ImageMimeType


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """What a multimodal LLM returned; token counts are None when not reported."""

    text: str
    input_tokens: int | None
    output_tokens: int | None
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class VectorRecord:
    """A vector with the record it belongs to, ready to store."""

    record_id: str
    kind: RecordKind
    reference_id: str
    content_sha256: str
    vector: Vector


@dataclass(frozen=True, slots=True)
class StoredRecord:
    """What the store knows about a stored record, without its vector."""

    kind: RecordKind
    reference_id: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One search result: cosine similarity, highest first."""

    record_id: str
    reference_id: str
    score: float


@dataclass(frozen=True, slots=True)
class ExtractedFigure:
    """A figure rendered from a page region."""

    index: int
    bbox: BoundingBox
    png: bytes = field(repr=False)
    width_px: int
    height_px: int


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """The text and figures of one page."""

    number: int
    text: str
    figures: tuple[ExtractedFigure, ...]
    skipped_images: int
    downscaled_images: int


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Everything extracted from one PDF."""

    page_count: int
    pages: tuple[ExtractedPage, ...]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of one page's text."""

    chunk_id: str
    doc_id: str
    page: int
    text: str


@dataclass(frozen=True, slots=True)
class Figure:
    """A figure of the corpus; its PNG lives in the workspace."""

    figure_id: str
    doc_id: str
    page: int
    index: int
    bbox: BoundingBox
    width_px: int
    height_px: int
    png_sha256: str


@dataclass(frozen=True, slots=True)
class Document:
    """One ingested PDF."""

    doc_id: str
    file_name: str
    sha256: str
    page_count: int
    chunks: tuple[Chunk, ...]
    figures: tuple[Figure, ...]
    skipped_images: int
    downscaled_images: int


@dataclass(frozen=True, slots=True)
class Corpus:
    """Every ingested document and the chunking that produced its chunks."""

    chunk_size: int
    chunk_overlap: int
    documents: tuple[Document, ...]


@dataclass(frozen=True, slots=True)
class Description:
    """A cached figure description, or the reason the LLM gave none."""

    image_sha256: str
    llm_model_id: str
    prompt_sha256: str
    status: DescriptionStatus
    text: str | None
    reason: str | None
    input_tokens: int | None
    output_tokens: int | None
