"""Settings read from the environment and .env; the only reader of the environment."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from mmrag.core.errors import ConfigurationError

type ThinkingLevelName = Literal["minimal", "low", "medium", "high", "xhigh"]
type QueryTask = Literal["question answering", "search result", "none"]


class Settings(BaseSettings):
    """Every setting, with its default."""

    model_config = SettingsConfigDict(
        env_prefix="MMRAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # Two fields, not one with alias choices, so a blank GOOGLE_API_KEY= copied from
    # .env.example cannot hide a GEMINI_API_KEY set in the environment.
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    embedding_provider: str = Field(default="gemini", min_length=1)
    llm_provider: str = Field(default="gemini", min_length=1)
    llm_model: str = Field(default="gemini-4-hydrogen", min_length=1)
    gemini_thinking_level: ThinkingLevelName | None = "low"
    gemini_query_task: QueryTask = "question answering"
    gemini_embedding_rpm: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    gemini_llm_rpm: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    gemini_llm_timeout_seconds: float = Field(default=300.0, gt=0, allow_inf_nan=False)
    data_dir: Path = Path(".mmrag")

    @field_validator("google_api_key", "gemini_api_key", "gemini_thinking_level", mode="before")
    @classmethod
    def _blank_means_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def api_key(self) -> SecretStr | None:
        """The API key, preferring GOOGLE_API_KEY as Google's SDK does."""
        if self.google_api_key is not None:
            return self.google_api_key
        return self.gemini_api_key


def load_settings(env_file: Path | None = Path(".env")) -> Settings:
    """Read the settings; a validation failure names fields and error types, never values."""
    try:
        return Settings(_env_file=env_file)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, problem['loc']))}: {problem['type']}" for problem in error.errors()
        )
        message = f"Invalid settings: {problems}. Check your environment and .env file."
        raise ConfigurationError(message) from error
