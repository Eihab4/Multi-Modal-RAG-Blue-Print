"""The google-genai client the Gemini adapters share, request pacing, and error translation."""

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx2
from google import genai
from google.genai import errors, types

from mmrag.core.errors import (
    ConfigurationError,
    ProviderError,
    ProviderRequestError,
    ProviderUnavailableError,
    RateLimitError,
)

API_VERSION = "v1"
RATE_LIMIT_PAGE = "https://aistudio.google.com/rate-limit"
MODELS_PAGE = "https://ai.google.dev/gemini-api/docs/models"
# Raw bytes; about 18.7 MB in base64, under the 20 MB limit on a whole request
# (https://ai.google.dev/gemini-api/docs/image-understanding, read 2026-12-03).
MAX_INLINE_BYTES_PER_REQUEST = 14_000_000
RETRY_STATUS_CODES = (408, 429, 500, 502, 503, 504)

_HTTP_BAD_REQUEST = 400
_HTTP_FORBIDDEN = 403
_HTTP_NOT_FOUND = 404
_HTTP_REQUEST_TIMEOUT = 408
_HTTP_TOO_MANY_REQUESTS = 429
_HTTP_SERVER_ERROR = 500
_SECONDS_PER_MINUTE = 60.0
_ACCESS_STATUSES = ("FAILED_PRECONDITION", "PERMISSION_DENIED")

type GeminiCallError = errors.APIError | httpx2.TransportError | json.JSONDecodeError

# What a Gemini adapter catches around an SDK call: APIError for every answer that is not
# HTTP 200, httpx2 transport errors once the SDK's retries are used up, and JSONDecodeError
# for a 200 answer whose body is not JSON (a proxy or captive portal).
GEMINI_CALL_ERRORS: tuple[
    type[errors.APIError], type[httpx2.TransportError], type[json.JSONDecodeError]
] = (errors.APIError, httpx2.TransportError, json.JSONDecodeError)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """The SDK's retry settings: waits double from initial_delay up to max_delay."""

    attempts: int = 6
    initial_delay: float = 4.0
    max_delay: float = 60.0
    jitter: float = 1.0


# Waits of 4, 8, 16, 32 and 60 seconds: about two minutes, past two one-minute windows.
PRODUCTION_RETRY = RetryPolicy()
# Busy answers (503) seem to count against the free tier's daily request limit (20 a day for
# gemini-4-hydrogen when first run on 2026-12-03), so the LLM tries only twice; running the same
# command again later continues where it stopped.
LLM_RETRY = RetryPolicy(attempts=2)


def create_gemini_client(
    api_key: str,
    *,
    timeout_seconds: float,
    retry: RetryPolicy,
    transport: httpx2.BaseTransport | None = None,
) -> genai.Client:
    """Return a Gemini Developer API client with a pinned API version, a timeout and retries.

    The caller must keep the client referenced while it is used: the SDK closes the HTTP
    connection when the client object is garbage-collected. Tests pass a MockTransport.
    """
    if not api_key.strip():
        raise ConfigurationError("The Gemini API key is empty.")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ConfigurationError(
            f"The Gemini request timeout must be a positive number of seconds, "
            f"got {timeout_seconds!r}."
        )
    http_options = types.HttpOptions(
        api_version=API_VERSION,
        # The SDK wants whole milliseconds and treats 0 as "no timeout", hence the round-up.
        timeout=math.ceil(timeout_seconds * 1000),
        client_args=None if transport is None else {"transport": transport},
        retry_options=types.HttpRetryOptions(
            attempts=retry.attempts,
            initial_delay=retry.initial_delay,
            max_delay=retry.max_delay,
            exp_base=2.0,
            jitter=retry.jitter,
            http_status_codes=list(RETRY_STATUS_CODES),
        ),
    )
    # vertexai=False pins the Developer API even when GOOGLE_GENAI_USE_VERTEXAI is set.
    return genai.Client(api_key=api_key, vertexai=False, http_options=http_options)


class RequestPacer:
    """Spaces requests so a per-minute limit is respected rather than hit and retried."""

    def __init__(
        self,
        requests_per_minute: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(requests_per_minute) or requests_per_minute < 0:
            raise ValueError(
                f"requests per minute must be 0 or a positive number, got {requests_per_minute!r}"
            )
        self._interval = (
            0.0 if requests_per_minute == 0 else _SECONDS_PER_MINUTE / requests_per_minute
        )
        self._clock = clock
        self._sleep = sleep
        self._last_turn: float | None = None

    def wait_turn(self) -> None:
        """Sleep until the interval has passed since the previous turn; 0 never sleeps."""
        if self._interval == 0.0:
            return
        if self._last_turn is not None:
            remaining = self._last_turn + self._interval - self._clock()
            if remaining > 0:
                self._sleep(remaining)
        self._last_turn = self._clock()


def to_provider_error(error: GeminiCallError, *, model: str, model_setting: str) -> ProviderError:
    """Translate an SDK or transport failure into this project's provider error, with a hint.

    The caller raises the result with ``from error`` so the cause is kept.
    """
    if isinstance(error, httpx2.TransportError):
        return ProviderUnavailableError(
            f"{model}: no answer ({type(error).__name__}: {error}). "
            "Google's service did not answer in time."
        )
    if isinstance(error, json.JSONDecodeError):
        return ProviderUnavailableError(
            f"{model}: the answer was not JSON, so something between you and Google (a proxy or "
            "a captive portal) answered instead."
        )
    detail = f"{model}: HTTP {error.code}"
    if error.status:
        detail += f" {error.status}"
    if error.message:
        detail += f": {error.message}"
    hinted = f"{detail} {_hint(error, model, model_setting)}".rstrip()
    if error.code == _HTTP_TOO_MANY_REQUESTS:
        return RateLimitError(hinted)
    is_client_error = _HTTP_BAD_REQUEST <= error.code < _HTTP_SERVER_ERROR
    if is_client_error and error.code != _HTTP_REQUEST_TIMEOUT:
        return ProviderRequestError(hinted)
    return ProviderUnavailableError(hinted)


def _hint(error: errors.APIError, model: str, model_setting: str) -> str:
    if error.code == _HTTP_TOO_MANY_REQUESTS:
        return (
            "The SDK retried it before giving up. A per-minute limit clears within a minute; "
            "a daily limit resets at midnight Pacific time. Your project's limits: "
            f"{RATE_LIMIT_PAGE} (set MMRAG_GEMINI_EMBEDDING_RPM and MMRAG_GEMINI_LLM_RPM to match)."
        )
    if error.code in (_HTTP_BAD_REQUEST, _HTTP_FORBIDDEN) and error.status in _ACCESS_STATUSES:
        return (
            "The Gemini API free tier may not be available for this project or country; "
            "see the README section Troubleshooting."
        )
    if error.code == _HTTP_BAD_REQUEST and "api key" in (error.message or "").lower():
        return "Check GOOGLE_API_KEY (or GEMINI_API_KEY) in .env."
    if error.code == _HTTP_NOT_FOUND:
        return (
            f"Model {model} was not found; it may have been renamed or retired. "
            f"Current ids: {MODELS_PAGE}. To change it: {model_setting}."
        )
    if error.code >= _HTTP_SERVER_ERROR or error.code == _HTTP_REQUEST_TIMEOUT:
        return "Google's service did not answer in time."
    return ""
