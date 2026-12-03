import base64
import dataclasses
import logging

import pytest
from fake_gemini import (
    FakeGemini,
    TokenUsage,
    generate_body,
    generate_reply,
    reply_error,
    reply_json,
)

from mmrag.core.config import ThinkingLevelName
from mmrag.core.errors import (
    EmptyResponseError,
    ProviderRequestError,
    ProviderUnavailableError,
    RateLimitError,
)
from mmrag.core.schemas import ImageInput
from mmrag.providers.gemini_client import LLM_RETRY, RequestPacer
from mmrag.providers.gemini_llm import GeminiLLM

PNG = ImageInput(b"\x89PNG-figure", "image/png")
JPEG = ImageInput(b"\xff\xd8jpeg", "image/jpeg")


class _CountingPacer(RequestPacer):
    def __init__(self) -> None:
        super().__init__(0)
        self.turns = 0

    def wait_turn(self) -> None:
        self.turns += 1


def _llm(
    fake: FakeGemini, level: ThinkingLevelName | None = "low", pacer: RequestPacer | None = None
) -> GeminiLLM:
    return GeminiLLM(
        fake.client(),
        model="gemini-4-hydrogen",
        thinking_level=level,
        pacer=pacer or RequestPacer(0),
    )


def test_parts_are_one_user_turn_in_order() -> None:
    fake = FakeGemini()
    _llm(fake).generate(["q", PNG, "t", JPEG])
    body = generate_body(fake.bodies()[0])
    assert body.role == "user"
    assert body.parts[0] == {"text": "q"}
    assert body.parts[2] == {"text": "t"}
    for part, image in ((body.parts[1], PNG), (body.parts[3], JPEG)):
        inline = part["inlineData"]
        assert isinstance(inline, dict)
        assert inline["mime_type"] == image.mime_type
        assert base64.urlsafe_b64decode(inline["data"]) == image.data


def test_system_text_is_sent_as_system_instruction() -> None:
    fake = FakeGemini()
    _llm(fake).generate(["q"], system="Be brief.")
    assert generate_body(fake.bodies()[0]).system_text == "Be brief."


def test_thinking_level_is_sent_and_none_sends_nothing() -> None:
    fake = FakeGemini()
    _llm(fake, "low").generate(["q"])
    _llm(fake, None).generate(["q"])
    first, second = (generate_body(body) for body in fake.bodies())
    assert first.generation_config == {"thinkingConfig": {"thinking_level": "LOW"}}
    assert second.generation_config == {}


def test_no_sampling_or_output_cap_is_sent() -> None:
    fake = FakeGemini()
    _llm(fake).generate(["q"], system="s")
    sent = str(fake.bodies()[0])
    for name in ("temperature", "topP", "topK", "candidateCount", "maxOutputTokens"):
        assert name not in sent


def test_url_names_the_model_and_api_version() -> None:
    fake = FakeGemini()
    _llm(fake).generate(["q"])
    assert fake.requests[0].url.path.endswith("/v1/models/gemini-4-hydrogen:generateContent")


def test_tokens_are_reported() -> None:
    fake = FakeGemini()
    usage = TokenUsage(prompt=100, candidates=20, thoughts=30)
    fake.always(reply_json(generate_reply("Blue.", usage=usage)))
    response = _llm(fake).generate(["q"])
    assert (response.text, response.input_tokens, response.output_tokens) == ("Blue.", 100, 50)
    assert not response.truncated


def test_missing_usage_gives_none() -> None:
    response = _llm(FakeGemini()).generate(["q"])
    assert (response.input_tokens, response.output_tokens) == (None, None)


def test_thought_parts_are_not_in_the_text() -> None:
    fake = FakeGemini()
    parts = [{"text": "Let me think.", "thought": True}, {"text": "Blue."}]
    candidate = {"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}
    fake.always(reply_json({"candidates": [candidate]}))
    assert _llm(fake).generate(["q"]).text == "Blue."


def test_blocked_prompt_raises_empty_response_with_reason() -> None:
    fake = FakeGemini()
    fake.always(reply_json({"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(EmptyResponseError, match="SAFETY"):
        _llm(fake).generate(["q"])


def test_candidate_without_text_raises_empty_response() -> None:
    fake = FakeGemini()
    fake.always(reply_json(generate_reply(None, finish_reason="RECITATION")))
    with pytest.raises(EmptyResponseError, match="RECITATION"):
        _llm(fake).generate(["q"])


def test_blank_text_raises_empty_response() -> None:
    fake = FakeGemini()
    fake.always(reply_json(generate_reply("   ")))
    with pytest.raises(EmptyResponseError):
        _llm(fake).generate(["q"])


def test_max_tokens_finish_sets_truncated(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeGemini()
    fake.always(reply_json(generate_reply("Partial", finish_reason="MAX_TOKENS")))
    response = _llm(fake).generate(["q"])
    assert response.truncated
    assert any(record.getMessage() == "gemini_response_incomplete" for record in caplog.records)


@pytest.mark.parametrize("parts", ["a bare string", []])
def test_bare_string_and_empty_parts_raise_value_error(parts: str | list[str]) -> None:
    fake = FakeGemini()
    with pytest.raises(ValueError):
        _llm(fake).generate(parts)
    assert fake.requests == []


def test_images_over_the_inline_limit_raise_before_sending() -> None:
    fake = FakeGemini()
    image = ImageInput(b"x" * 7_000_001, "image/png")
    with pytest.raises(ProviderRequestError, match="--top-k-images"):
        _llm(fake).generate(["q", image, image])
    assert fake.requests == []


def test_error_mapping_429_and_503() -> None:
    fake = FakeGemini()
    fake.always(reply_error(429))
    with pytest.raises(RateLimitError):
        _llm(fake).generate(["q"])
    fake.always(reply_error(503))
    with pytest.raises(ProviderUnavailableError):
        _llm(fake).generate(["q"])


def test_404_names_the_llm_setting() -> None:
    fake = FakeGemini()
    fake.always(reply_error(404, "not found", "NOT_FOUND"))
    with pytest.raises(ProviderRequestError, match="MMRAG_LLM_MODEL"):
        _llm(fake).generate(["q"])


def test_each_request_waits_for_the_pacer() -> None:
    pacer = _CountingPacer()
    llm = _llm(FakeGemini(), pacer=pacer)
    llm.generate(["q"])
    llm.generate(["q"])
    assert pacer.turns == 2


def test_model_id_includes_thinking_level() -> None:
    assert _llm(FakeGemini(), "low").model_id == "gemini:gemini-4-hydrogen:thinking-low"
    assert _llm(FakeGemini(), None).model_id == "gemini:gemini-4-hydrogen"


def test_completed_call_is_logged_without_text(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="mmrag")
    _llm(FakeGemini()).generate(["secret question"])
    assert any(record.getMessage() == "gemini_generate_completed" for record in caplog.records)
    assert all("secret question" not in str(vars(record)) for record in caplog.records)


def test_llm_retry_policy_tries_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    # Busy answers (503) seem to count against the free tier's daily request limit,
    # so the LLM tries only twice.
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda seconds: None)
    fake = FakeGemini()
    fake.always(reply_error(503))
    llm = GeminiLLM(
        fake.client(dataclasses.replace(LLM_RETRY, jitter=0.0)),
        model="gemini-4-hydrogen",
        thinking_level="low",
        pacer=RequestPacer(0),
    )
    with pytest.raises(ProviderUnavailableError):
        llm.generate(["q"])
    assert len(fake.requests) == 2
