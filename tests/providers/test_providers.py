from pathlib import Path
from types import MappingProxyType

import pytest
from fakes import FakeEmbedder
from google import genai

from mmrag import providers
from mmrag.core.config import Settings, load_settings
from mmrag.core.errors import ConfigurationError
from mmrag.core.interfaces import TextEmbedder
from mmrag.providers import EMBEDDING_PROVIDERS, LLM_PROVIDERS, build_embedder, build_llm, gemini
from mmrag.providers.gemini import make_embedder, make_llm
from mmrag.providers.gemini_client import (
    LLM_RETRY,
    PRODUCTION_RETRY,
    RetryPolicy,
    create_gemini_client,
)
from mmrag.providers.gemini_embedder import GeminiEmbedder


def _fake_factory(settings: Settings) -> TextEmbedder:
    return FakeEmbedder()


def test_gemini_is_the_registered_default() -> None:
    assert set(EMBEDDING_PROVIDERS) == {"gemini"}
    assert set(LLM_PROVIDERS) == {"gemini"}
    # Read-only at runtime; an assignment test could not pass strict mypy on a Mapping.
    assert isinstance(EMBEDDING_PROVIDERS, MappingProxyType)
    assert isinstance(LLM_PROVIDERS, MappingProxyType)


def test_unknown_provider_raises_configuration_error_listing_known_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MMRAG_EMBEDDING_PROVIDER", "nope")
    monkeypatch.setenv("MMRAG_LLM_PROVIDER", "nope")
    settings = load_settings(env_file=None)
    with pytest.raises(ConfigurationError, match=r"'nope'.*gemini"):
        build_embedder(settings)
    with pytest.raises(ConfigurationError, match=r"'nope'.*gemini"):
        build_llm(settings)


def test_a_custom_registry_entry_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMRAG_EMBEDDING_PROVIDER", "fake")
    embedder = build_embedder(load_settings(env_file=None), {"fake": _fake_factory})
    assert isinstance(embedder, FakeEmbedder)


def test_registry_is_read_when_called(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers, "EMBEDDING_PROVIDERS", MappingProxyType({"fake": _fake_factory}))
    monkeypatch.setenv("MMRAG_EMBEDDING_PROVIDER", "fake")
    assert isinstance(build_embedder(load_settings(env_file=None)), FakeEmbedder)


def test_missing_key_message_names_both_variables_and_the_folder() -> None:
    settings = load_settings(env_file=None)
    for factory in (make_embedder, make_llm):
        with pytest.raises(ConfigurationError) as raised:
            factory(settings)
        message = str(raised.value)
        assert "GOOGLE_API_KEY" in message
        assert "GEMINI_API_KEY" in message
        assert str(Path.cwd()) in message


def test_gemini_factories_build_adapters_with_the_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    settings = load_settings(env_file=None)
    assert make_llm(settings).model_id == "gemini:gemini-4-hydrogen:thinking-low"
    assert isinstance(make_embedder(settings), GeminiEmbedder)


def test_llm_factory_retries_less_than_the_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    policies: list[RetryPolicy] = []

    def spy(api_key: str, *, timeout_seconds: float, retry: RetryPolicy) -> genai.Client:
        policies.append(retry)
        return create_gemini_client(api_key, timeout_seconds=timeout_seconds, retry=retry)

    monkeypatch.setattr(gemini, "create_gemini_client", spy)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    settings = load_settings(env_file=None)
    make_embedder(settings)
    make_llm(settings)
    assert policies == [PRODUCTION_RETRY, LLM_RETRY]
    assert LLM_RETRY.attempts == 2
