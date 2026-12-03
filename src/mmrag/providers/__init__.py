"""Provider adapters, chosen by name: the only package that imports google-genai and httpx2.

To add a provider, write an adapter module and a factory like those in gemini.py, add one
entry to a registry below, and add the provider's settings to config.py and .env.example.
"""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from mmrag.core.config import Settings
from mmrag.core.errors import ConfigurationError
from mmrag.core.interfaces import MultimodalLLM, TextEmbedder
from mmrag.providers import gemini

type EmbedderFactory = Callable[[Settings], TextEmbedder]
type LLMFactory = Callable[[Settings], MultimodalLLM]

EMBEDDING_PROVIDERS: Mapping[str, EmbedderFactory] = MappingProxyType(
    {"gemini": gemini.make_embedder}
)
LLM_PROVIDERS: Mapping[str, LLMFactory] = MappingProxyType({"gemini": gemini.make_llm})


def build_embedder(
    settings: Settings, providers: Mapping[str, EmbedderFactory] | None = None
) -> TextEmbedder:
    """The embedder named by MMRAG_EMBEDDING_PROVIDER (from EMBEDDING_PROVIDERS by default)."""
    registry = EMBEDDING_PROVIDERS if providers is None else providers
    factory = registry.get(settings.embedding_provider)
    if factory is None:
        raise ConfigurationError(
            f"Unknown embedding provider {settings.embedding_provider!r}. "
            f"Known: {', '.join(sorted(registry))}."
        )
    return factory(settings)


def build_llm(
    settings: Settings, providers: Mapping[str, LLMFactory] | None = None
) -> MultimodalLLM:
    """The LLM named by MMRAG_LLM_PROVIDER (from LLM_PROVIDERS by default)."""
    registry = LLM_PROVIDERS if providers is None else providers
    factory = registry.get(settings.llm_provider)
    if factory is None:
        raise ConfigurationError(
            f"Unknown LLM provider {settings.llm_provider!r}. Known: {', '.join(sorted(registry))}."
        )
    return factory(settings)
