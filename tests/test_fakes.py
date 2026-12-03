import math

import pytest
from fakes import FakeEmbedder, RecordingLLM, TextOnlyEmbedder

from mmrag.core.errors import EmptyResponseError, ProviderRequestError, RateLimitError
from mmrag.core.interfaces import MultimodalEmbedder
from mmrag.core.schemas import ImageInput, Vector


def _cosine(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_fake_embedder_satisfies_the_multimodal_protocol() -> None:
    assert isinstance(FakeEmbedder(), MultimodalEmbedder)
    assert not isinstance(TextOnlyEmbedder(), MultimodalEmbedder)


def test_fake_vectors_are_unit_length_and_deterministic() -> None:
    first = FakeEmbedder().embed_documents(["a pump", "a valve"])
    second = FakeEmbedder().embed_documents(["a pump", "a valve"])
    assert first == second
    for vector in first + FakeEmbedder().embed_images([ImageInput(b"png", "image/png")]):
        assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0)


def test_query_equal_to_document_scores_one() -> None:
    embedder = FakeEmbedder()
    document = embedder.embed_documents(["the dust collector"])[0]
    query = embedder.embed_queries(["the dust collector"])[0]
    assert math.isclose(_cosine(document, query), 1.0)


def test_fake_embedder_ranks_shared_words_higher() -> None:
    embedder = FakeEmbedder()
    red, blue = embedder.embed_documents(["The pump is red.", "The valve is blue."])
    query = embedder.embed_queries(["Which part is red?"])[0]
    assert _cosine(query, red) > _cosine(query, blue)


def test_fake_embedder_fails_on_the_configured_call() -> None:
    embedder = FakeEmbedder(fail_on_call=2)
    embedder.embed_documents(["a"])
    with pytest.raises(RateLimitError):
        embedder.embed_queries(["b"])
    assert embedder.calls == [("embed_documents", 1), ("embed_queries", 1)]
    custom = FakeEmbedder(fail_on_call=1, failure=ProviderRequestError("bad"))
    with pytest.raises(ProviderRequestError):
        custom.embed_images([ImageInput(b"x", "image/png")])


def test_recording_llm_records_parts_and_system() -> None:
    llm = RecordingLLM(["first"])
    image = ImageInput(b"png", "image/png")
    response = llm.generate(["question", image], system="be brief")
    assert response.text == "first"
    assert llm.requests == [(("question", image), "be brief")]
    assert llm.generate(["again"]).text == "fake answer"


def test_recording_llm_empty_reply_raises() -> None:
    with pytest.raises(EmptyResponseError):
        RecordingLLM([""]).generate(["q"])


def test_recording_llm_truncated_reply_is_marked() -> None:
    response = RecordingLLM(["TRUNCATED:partial"]).generate(["q"])
    assert response.truncated
    assert response.text == "partial"


def test_recording_llm_fails_on_the_configured_call() -> None:
    llm = RecordingLLM(["a", "b"], fail_on_call=2)
    assert llm.generate(["q"]).text == "a"
    with pytest.raises(RateLimitError):
        llm.generate(["q"])
    assert len(llm.requests) == 2
    assert llm.generate(["q"]).text == "b"


def test_image_input_repr_hides_bytes() -> None:
    assert "xxxx" not in repr(ImageInput(b"x" * 100, "image/png"))
