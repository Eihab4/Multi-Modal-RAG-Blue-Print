"""Protocols that core logic depends on. Providers implement them; nothing else lives here."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from mmrag.core.schemas import (
    ExtractedDocument,
    ImageInput,
    LLMResponse,
    RecordKind,
    SearchHit,
    StoredRecord,
    Vector,
    VectorRecord,
)


class TextEmbedder(Protocol):
    """Turns text into vectors.

    Embedders return exactly one vector per input, in order, or raise. They may split a call
    into several requests to respect their provider's limits. They retry transient failures
    themselves and raise RateLimitError or ProviderUnavailableError when they give up.
    Vectors need not be unit length: the store normalises them.
    """

    @property
    def model_id(self) -> str:
        """Names everything that changes the vectors (model and text format)."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed texts to be searched: one vector per text, in order."""
        ...

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed questions: one vector per question, in order, batched like documents."""
        ...


@runtime_checkable
class MultimodalEmbedder(TextEmbedder, Protocol):
    """A text embedder that also embeds images into the same vector space."""

    def embed_images(self, images: Sequence[ImageInput]) -> list[Vector]:
        """Embed images: one vector per image, in order."""
        ...


class MultimodalLLM(Protocol):
    """Generates text from text and images."""

    @property
    def model_id(self) -> str:
        """Names everything that changes the output (for Gemini, the thinking level too)."""
        ...

    def generate(
        self, parts: Sequence[str | ImageInput], *, system: str | None = None
    ) -> LLMResponse:
        """Answer from the parts, in order, as one user turn.

        An empty sequence and a bare str (which would be sent letter by letter) are rejected
        with ValueError. Token counts may be None; truncated is true when the provider says
        the output ended early.
        """
        ...


class VectorStore(Protocol):
    """Stores vectors with their records and searches them by cosine similarity."""

    def add(self, records: Sequence[VectorRecord]) -> None:
        """Store the records, durable when this returns.

        A duplicate id or an invalid vector (empty, wrong dimension, not finite, zero) raises
        ValueError and nothing is stored.
        """
        ...

    def stored(self) -> Mapping[str, StoredRecord]:
        """Every stored record by id."""
        ...

    def search(self, query: Vector, *, kind: RecordKind, k: int) -> list[SearchHit]:
        """The k records of that kind closest to the query, highest first, ties by record id.

        k below 1 raises ValueError; k above the count returns every record of that kind.
        """
        ...


class PdfExtractor(Protocol):
    """Reads a PDF's text and figures."""

    def extract(self, path: Path) -> ExtractedDocument:
        """Extract every page. Writes nothing; call from one thread at a time."""
        ...
