import hashlib

import pytest
from fakes import RecordingLLM

from mmrag.core.errors import IndexMismatchError, RateLimitError
from mmrag.core.hashing import sha256_text
from mmrag.core.schemas import Description, ImageInput, StoredRecord
from mmrag.ingest.figure_descriptions import (
    DESCRIBE_PROMPT,
    DESCRIBE_SYSTEM,
    PROMPT_SHA256,
    check_description_model,
    describe_figure,
    description_texts_by_hash,
    find_description,
    refused_image_hashes,
)

PNG = b"\x89PNG figure"


def _described(text: str, model: str = "fake:llm", prompt: str = PROMPT_SHA256) -> Description:
    return Description("img", model, prompt, "described", text, None, 10, 5)


def test_prompt_is_ascii_and_hash_is_stable() -> None:
    assert DESCRIBE_PROMPT.isascii()
    expected = hashlib.sha256(f"{DESCRIBE_SYSTEM}\n{DESCRIBE_PROMPT}".encode()).hexdigest()
    assert expected == PROMPT_SHA256


def test_describe_sends_prompt_and_image_with_system() -> None:
    llm = RecordingLLM(["  A red pump.  "])
    description = describe_figure(llm, PNG, "img")
    assert llm.requests == [((DESCRIBE_PROMPT, ImageInput(PNG, "image/png")), DESCRIBE_SYSTEM)]
    assert description == Description(
        "img", "fake:llm", PROMPT_SHA256, "described", "A red pump.", None, 10, 5
    )


def test_empty_reply_is_recorded_as_refused() -> None:
    description = describe_figure(RecordingLLM([""]), PNG, "img")
    assert (description.status, description.text, description.reason) == (
        "refused",
        None,
        "blocked",
    )


def test_truncated_reply_is_recorded_as_refused() -> None:
    description = describe_figure(RecordingLLM(["TRUNCATED:A red"]), PNG, "img")
    assert (description.status, description.reason) == ("refused", "the answer was cut off")


def test_refusal_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    describe_figure(RecordingLLM([""]), PNG, "img")
    assert [record.getMessage() for record in caplog.records] == ["description_refused"]


def test_rate_limit_propagates() -> None:
    with pytest.raises(RateLimitError):
        describe_figure(RecordingLLM(fail_on_call=1), PNG, "img")


def test_find_description_matches_image_model_and_prompt() -> None:
    cache = [_described("a", model="fake:other"), _described("b"), _described("c", prompt="old")]
    found = find_description(cache, "img", "fake:llm")
    assert found is not None
    assert found.text == "b"
    assert find_description(cache, "other-image", "fake:llm") is None


def test_texts_by_hash_and_refused_hashes() -> None:
    refused = Description("bad", "fake:llm", PROMPT_SHA256, "refused", None, "blocked", None, None)
    cache = [_described("A red pump."), refused]
    assert description_texts_by_hash(cache) == {sha256_text("A red pump."): "A red pump."}
    assert refused_image_hashes(cache) == frozenset({"bad"})


def _stored(text: str) -> dict[str, StoredRecord]:
    return {
        "image_description:d:p1:f1": StoredRecord("image_description", "d:p1:f1", sha256_text(text))
    }


def test_check_description_model_accepts_the_current_model() -> None:
    check_description_model(_stored("A red pump."), [_described("A red pump.")], "fake:llm")


def test_check_description_model_rejects_another_model() -> None:
    with pytest.raises(IndexMismatchError, match=r"fake:old.*fake:llm"):
        check_description_model(
            _stored("A red pump."), [_described("A red pump.", model="fake:old")], "fake:llm"
        )


def test_check_description_model_rejects_a_missing_cache_entry() -> None:
    with pytest.raises(IndexMismatchError, match=r"no longer in descriptions\.json"):
        check_description_model(_stored("A red pump."), [], "fake:llm")
