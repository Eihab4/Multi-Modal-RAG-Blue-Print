from pathlib import Path

import pytest

from mmrag.core.config import load_settings
from mmrag.core.errors import ConfigurationError


def test_defaults_without_environment() -> None:
    settings = load_settings(env_file=None)
    assert settings.llm_model == "gemini-4-hydrogen"
    assert settings.gemini_thinking_level == "low"
    assert settings.gemini_query_task == "question answering"
    assert settings.gemini_embedding_rpm == 5.0
    assert settings.gemini_llm_rpm == 5.0
    assert settings.gemini_llm_timeout_seconds == 300.0
    assert settings.data_dir == Path(".mmrag")
    assert settings.api_key() is None


def test_environment_overrides_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("MMRAG_LLM_MODEL=from-file\n", encoding="utf-8")
    monkeypatch.setenv("MMRAG_LLM_MODEL", "from-env")
    assert load_settings(env_file=env_file).llm_model == "from-env"


def test_env_file_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GOOGLE_API_KEY=abc\nOTHER_TOOL=1\n", encoding="utf-8")
    key = load_settings(env_file=env_file).api_key()
    assert key is not None
    assert key.get_secret_value() == "abc"


def test_gemini_api_key_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    key = load_settings(env_file=None).api_key()
    assert key is not None
    assert key.get_secret_value() == "g"


def test_google_key_wins_when_both_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    key = load_settings(env_file=None).api_key()
    assert key is not None
    assert key.get_secret_value() == "k"


def test_blank_google_key_falls_back_to_gemini_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GOOGLE_API_KEY=\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    key = load_settings(env_file=env_file).api_key()
    assert key is not None
    assert key.get_secret_value() == "g"


def test_empty_thinking_level_means_model_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MMRAG_GEMINI_THINKING_LEVEL", "")
    assert load_settings(env_file=None).gemini_thinking_level is None


def test_invalid_value_raises_configuration_error_without_the_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MMRAG_GEMINI_QUERY_TASK", "bogus-secret-text")
    with pytest.raises(ConfigurationError) as raised:
        load_settings(env_file=None)
    assert "gemini_query_task" in str(raised.value)
    assert "bogus-secret-text" not in str(raised.value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MMRAG_GEMINI_LLM_RPM", "-1"),
        ("MMRAG_GEMINI_LLM_TIMEOUT_SECONDS", "0"),
        ("MMRAG_GEMINI_EMBEDDING_RPM", "nan"),
    ],
)
def test_negative_rate_and_zero_timeout_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError):
        load_settings(env_file=None)


def test_key_is_masked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "abc")
    assert "abc" not in repr(load_settings(env_file=None))
