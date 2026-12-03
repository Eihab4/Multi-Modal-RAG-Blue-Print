"""Every approach: find the chunks and figures to send for a question.

Text chunks are ranked the same way for every approach. Figures are ranked by their
description vectors (hybrid), their image vectors (full), or both rankings fused (combined).
The query vector is shared and the search is local, so every indexed route is ranked on every
question; the approach only decides which ranking supplies the figures sent to the LLM.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from mmrag.core.interfaces import VectorStore
from mmrag.core.schemas import Approach, Chunk, Corpus, Figure, RecordKind, SearchHit, Vector
from mmrag.core.services import Services
from mmrag.ingest.corpus import chunks_by_id, figures_by_id
from mmrag.ingest.indexing import ensure_indexed, indexed_approaches
from mmrag.retrieve.fusion import reciprocal_rank_fusion

MAX_TOP_K = 20

type FigureRoute = Literal["description", "image", "combined", "page_adjacency"]

APPROACH_ROUTE: Mapping[Approach, FigureRoute] = MappingProxyType(
    {"hybrid": "description", "full": "image", "combined": "combined"}
)
ROUTE_LABELS: Mapping[FigureRoute, str] = MappingProxyType(
    {
        "description": "hybrid (by description)",
        "image": "full (by image)",
        "combined": "combined (fused)",
        "page_adjacency": "page adjacency (baseline, no figure search)",
    }
)


@dataclass(frozen=True, slots=True)
class Limits:
    """How many chunks and figures are sent to the LLM; each from 1 to MAX_TOP_K."""

    top_k_text: int = 4
    top_k_images: int = 2

    def __post_init__(self) -> None:
        for name, value in (("top_k_text", self.top_k_text), ("top_k_images", self.top_k_images)):
            if not 1 <= value <= MAX_TOP_K:
                raise ValueError(f"{name} must be from 1 to {MAX_TOP_K}, got {value}.")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk and its cosine score."""

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class RankedFigure:
    """A figure in a route's ranking: cosine for description and image, fused sum for combined."""

    figure_id: str
    score: float


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    """Which approach supplies the figures, and how many items are sent.

    With min_figure_score set, a figure is sent only when its cosine score reaches it: the
    description score for hybrid, the image score for full, either of the two for combined.
    Scores depend on the embedding model, so read them in `ask` output before choosing one.
    """

    approach: Approach
    limits: Limits
    min_figure_score: float | None = None

    def __post_init__(self) -> None:
        score = self.min_figure_score
        if score is not None and not -1.0 <= score <= 1.0:
            raise ValueError(f"min_figure_score must be from -1 to 1, got {score}.")


@dataclass(frozen=True, slots=True)
class Retrieval:
    """What one question retrieved; figures are those sent to the LLM."""

    approach: Approach
    chunks: tuple[RetrievedChunk, ...]
    figures: tuple[Figure, ...]
    figure_rankings: Mapping[FigureRoute, tuple[RankedFigure, ...]]


def _count(store: VectorStore, kind: RecordKind) -> int:
    return sum(1 for record in store.stored().values() if record.kind == kind)


def rank_figures(
    store: VectorStore, query: Vector, route: Literal["description", "image"]
) -> list[SearchHit]:
    """Every figure of one route, best first (the store is exact, so this is free)."""
    kind: RecordKind = "image_description" if route == "description" else "image"
    count = _count(store, kind)
    return store.search(query, kind=kind, k=count) if count else []


def rank_all_chunks(store: VectorStore, query: Vector) -> list[SearchHit]:
    """Every text chunk, best first."""
    count = _count(store, "text")
    return store.search(query, kind="text", k=count) if count else []


def fuse_figure_rankings(
    description: tuple[RankedFigure, ...], image: tuple[RankedFigure, ...]
) -> tuple[RankedFigure, ...]:
    """The combined route: both complete rankings fused; equal fused sums stay equal."""
    fused = reciprocal_rank_fusion(
        [[f.figure_id for f in description], [f.figure_id for f in image]]
    )
    return tuple(RankedFigure(figure_id, float(score)) for figure_id, score in fused)


def _ranked(hits: list[SearchHit]) -> tuple[RankedFigure, ...]:
    return tuple(RankedFigure(hit.reference_id, hit.score) for hit in hits)


def _figures_reaching(
    rankings: Mapping[FigureRoute, tuple[RankedFigure, ...]], approach: Approach, minimum: float
) -> frozenset[str]:
    """Figures whose cosine reaches the minimum on a route the approach searches."""
    routes: tuple[FigureRoute, ...] = (
        ("description", "image") if approach == "combined" else (APPROACH_ROUTE[approach],)
    )
    return frozenset(
        ranked.figure_id
        for route in routes
        for ranked in rankings[route]
        if ranked.score >= minimum
    )


def retrieve(
    services: Services, corpus: Corpus, query: Vector, request: RetrievalRequest
) -> Retrieval:
    """Rank chunks and every indexed figure route; send the requested approach's figures."""
    ensure_indexed(services, corpus, request.approach)
    store = services.store
    chunk_map = chunks_by_id(corpus)
    text_hits = store.search(query, kind="text", k=request.limits.top_k_text)
    chunks = tuple(RetrievedChunk(chunk_map[hit.reference_id], hit.score) for hit in text_hits)
    ready = indexed_approaches(services, corpus)
    rankings: dict[FigureRoute, tuple[RankedFigure, ...]] = {}
    if "hybrid" in ready:
        rankings["description"] = _ranked(rank_figures(store, query, "description"))
    if "full" in ready:
        rankings["image"] = _ranked(rank_figures(store, query, "image"))
    if "description" in rankings and "image" in rankings:
        rankings["combined"] = fuse_figure_rankings(rankings["description"], rankings["image"])
    figure_map = figures_by_id(corpus)
    candidates = rankings[APPROACH_ROUTE[request.approach]]
    if request.min_figure_score is not None:
        passing = _figures_reaching(rankings, request.approach, request.min_figure_score)
        candidates = tuple(f for f in candidates if f.figure_id in passing)
    sent = candidates[: request.limits.top_k_images]
    return Retrieval(
        approach=request.approach,
        chunks=chunks,
        figures=tuple(figure_map[f.figure_id] for f in sent),
        figure_rankings=MappingProxyType(rankings),
    )
