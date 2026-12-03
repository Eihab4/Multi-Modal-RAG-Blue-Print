"""Factories that build the Gemini adapters from the settings."""

from pathlib import Path

from mmrag.core.config import Settings
from mmrag.core.errors import ConfigurationError
from mmrag.core.interfaces import MultimodalLLM, TextEmbedder
from mmrag.providers.gemini_client import (
    LLM_RETRY,
    PRODUCTION_RETRY,
    RequestPacer,
    create_gemini_client,
)
from mmrag.providers.gemini_embedder import EMBEDDING_TIMEOUT_SECONDS, GeminiEmbedder
from mmrag.providers.gemini_llm import GeminiLLM


def _api_key(settings: Settings) -> str:
    key = settings.api_key()
    if key is None:
        raise ConfigurationError(
            "No Gemini API key found. Set GOOGLE_API_KEY (or GEMINI_API_KEY) in the environment "
            f"or in .env in the current folder ({Path.cwd()}). Get a key at "
            "https://aistudio.google.com/apikey; see .env.example."
        )
    return key.get_secret_value()


def make_embedder(settings: Settings) -> TextEmbedder:
    """The gemini-embedding-2 adapter with its own client and pacer."""
    client = create_gemini_client(
        _api_key(settings), timeout_seconds=EMBEDDING_TIMEOUT_SECONDS, retry=PRODUCTION_RETRY
    )
    return GeminiEmbedder(
        client,
        query_task=settings.gemini_query_task,
        pacer=RequestPacer(settings.gemini_embedding_rpm),
    )


def make_llm(settings: Settings) -> MultimodalLLM:
    """The Gemini LLM adapter for settings.llm_model with its own client and pacer."""
    client = create_gemini_client(
        _api_key(settings),
        timeout_seconds=settings.gemini_llm_timeout_seconds,
        retry=LLM_RETRY,
    )
    return GeminiLLM(
        client,
        model=settings.llm_model,
        thinking_level=settings.gemini_thinking_level,
        pacer=RequestPacer(settings.gemini_llm_rpm),
    )
