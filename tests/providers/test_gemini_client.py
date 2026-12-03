import dataclasses
import math

import httpx2
import pytest
from fake_gemini import FakeGemini, fail_with, reply_error, reply_text
from google import genai
from google.genai import types

from mmrag.core.errors import (
    ConfigurationError,
    ProviderError,
    ProviderRequestError,
    ProviderUnavailableError,
    RateLimitError,
)
from mmrag.providers.gemini_client import (
    GEMINI_CALL_ERRORS,
    MODELS_PAGE,
    PRODUCTION_RETRY,
    RATE_LIMIT_PAGE,
    RequestPacer,
    RetryPolicy,
    create_gemini_client,
    to_provider_error,
)

SETTING = "set MMRAG_TEST_MODEL"


def _embed_once(client: genai.Client) -> None:
    client.models.embed_content(
        model="gemini-embedding-2", contents=[types.Content(parts=[types.Part(text="x")])]
    )


def _provider_error(fake: FakeGemini) -> ProviderError:
    try:
        _embed_once(fake.client())
    except GEMINI_CALL_ERRORS as error:
        translated = to_provider_error(error, model="gemini-test", model_setting=SETTING)
        translated.__cause__ = error
        return translated
    raise AssertionError("the call did not fail")


def test_client_uses_the_developer_api_v1_and_the_key_header() -> None:
    fake = FakeGemini()
    _embed_once(fake.client())
    request = fake.requests[0]
    assert str(request.url).startswith("https://generativelanguage.googleapis.com/v1/")
    assert request.headers["x-goog-api-key"] == "test-key"


def test_vertex_environment_variable_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    fake = FakeGemini()
    _embed_once(fake.client())
    assert fake.requests[0].url.host == "generativelanguage.googleapis.com"


def test_blank_key_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError):
        create_gemini_client("  ", timeout_seconds=5.0, retry=PRODUCTION_RETRY)


@pytest.mark.parametrize("timeout", [0.0, -1.0, math.inf])
def test_bad_timeout_is_a_configuration_error(timeout: float) -> None:
    with pytest.raises(ConfigurationError):
        create_gemini_client("key", timeout_seconds=timeout, retry=PRODUCTION_RETRY)


def test_retries_follow_the_policy() -> None:
    fake = FakeGemini()
    fake.then(reply_error(429), reply_error(429), reply_error(429))
    _embed_once(fake.client(RetryPolicy(attempts=4, initial_delay=0, max_delay=0, jitter=0)))
    assert len(fake.requests) == 4


def test_production_policy_waits_about_two_minutes_in_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # tenacity binds nap.sleep as a default argument of Retrying.__init__, so only the
    # time.sleep that nap.sleep calls can be replaced.
    sleeps: list[float] = []
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)
    fake = FakeGemini()
    fake.always(reply_error(429))
    with pytest.raises(GEMINI_CALL_ERRORS):
        _embed_once(fake.client(dataclasses.replace(PRODUCTION_RETRY, jitter=0.0)))
    assert len(fake.requests) == 6
    assert sleeps == [4.0, 8.0, 16.0, 32.0, 60.0]


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (429, RateLimitError),
        (408, ProviderUnavailableError),
        (500, ProviderUnavailableError),
        (503, ProviderUnavailableError),
        (400, ProviderRequestError),
        (403, ProviderRequestError),
        (404, ProviderRequestError),
    ],
)
def test_error_mapping(status: int, expected: type[ProviderError]) -> None:
    fake = FakeGemini()
    fake.always(reply_error(status))
    error = _provider_error(fake)
    assert type(error) is expected
    assert isinstance(error.__cause__, GEMINI_CALL_ERRORS)


@pytest.mark.parametrize(
    ("status", "message", "google_status", "expected"),
    [
        (429, "quota", "RESOURCE_EXHAUSTED", ("midnight Pacific", RATE_LIMIT_PAGE)),
        (400, "Gemini API free tier is not available", "FAILED_PRECONDITION", ("free tier",)),
        (403, "denied", "PERMISSION_DENIED", ("free tier",)),
        (
            400,
            "API key not valid. Please pass a valid API key.",
            "INVALID_ARGUMENT",
            ("GOOGLE_API_KEY",),
        ),
        (404, "models/x is not found", "NOT_FOUND", (MODELS_PAGE, SETTING)),
    ],
)
def test_error_messages_carry_a_hint(
    status: int, message: str, google_status: str, expected: tuple[str, ...]
) -> None:
    fake = FakeGemini()
    fake.always(reply_error(status, message, google_status))
    text = str(_provider_error(fake))
    assert "gemini-test" in text
    assert str(status) in text
    for fragment in expected:
        assert fragment in text
    assert "run the same command" not in text


@pytest.mark.parametrize("error_type", [httpx2.ConnectError, httpx2.ReadTimeout, httpx2.ReadError])
def test_network_failures_map_to_unavailable(error_type: type[httpx2.TransportError]) -> None:
    fake = FakeGemini()
    fake.always(fail_with(error_type))
    assert isinstance(_provider_error(fake), ProviderUnavailableError)


def test_non_json_200_maps_to_unavailable() -> None:
    fake = FakeGemini()
    fake.always(reply_text("<html>captive portal</html>"))
    assert isinstance(_provider_error(fake), ProviderUnavailableError)


class _FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_pacer_spaces_requests() -> None:
    time = _FakeTime()
    pacer = RequestPacer(30, clock=time.clock, sleep=time.sleep)
    pacer.wait_turn()
    time.now = 0.5
    pacer.wait_turn()
    time.now = 5.0
    pacer.wait_turn()
    assert time.sleeps == [pytest.approx(1.5)]


def test_zero_disables_pacing() -> None:
    time = _FakeTime()
    pacer = RequestPacer(0, clock=time.clock, sleep=time.sleep)
    pacer.wait_turn()
    pacer.wait_turn()
    assert time.sleeps == []


@pytest.mark.parametrize("rate", [-1.0, math.inf, math.nan])
def test_negative_or_infinite_rate_raises_value_error(rate: float) -> None:
    with pytest.raises(ValueError, match="requests per minute"):
        RequestPacer(rate)
