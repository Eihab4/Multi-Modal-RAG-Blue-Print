"""Every approach: the providers and stores a command works with, bundled for core logic."""

from dataclasses import dataclass

from mmrag.core.errors import ConfigurationError
from mmrag.core.interfaces import (
    MultimodalEmbedder,
    MultimodalLLM,
    PdfExtractor,
    TextEmbedder,
    VectorStore,
)
from mmrag.core.schemas import Approach
from mmrag.core.workspace import Workspace


@dataclass(frozen=True, slots=True)
class Services:
    """What the commands use; only the command line builds the real ones."""

    workspace: Workspace
    embedder: TextEmbedder
    llm: MultimodalLLM
    store: VectorStore
    extractor: PdfExtractor


def require_multimodal(embedder: TextEmbedder) -> MultimodalEmbedder:
    """The embedder as a MultimodalEmbedder, or a ConfigurationError for a text-only one."""
    if not isinstance(embedder, MultimodalEmbedder):
        raise ConfigurationError(
            f"The configured embedder ({embedder.model_id}) cannot embed images, so the full "
            "and combined approaches are not available. Use --approach hybrid or a multimodal "
            "embedder."
        )
    return embedder


def default_approach(embedder: TextEmbedder) -> Approach:
    """Combined when the embedder can embed images, hybrid otherwise."""
    return "combined" if isinstance(embedder, MultimodalEmbedder) else "hybrid"
