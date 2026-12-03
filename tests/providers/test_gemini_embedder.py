import logging

import pytest
from fake_gemini import FakeGemini, embed_entries, reply_error, reply_json, reply_text

from mmrag.core.config import QueryTask
from mmrag.core.errors import ProviderRequestError, ProviderResponseError
from mmrag.core.schemas import ImageInput
from mmrag.providers.gemini_client import RequestPacer
from mmrag.providers.gemini_embedder import EMBEDDING_MODEL, GeminiEmbedder

PNG = ImageInput(b"\x89PNG-one", "image/png")


class _CountingPacer(RequestPacer):
    def __init__(self) -> None:
        super().__init__(0)
        self.turns = 0

    def wait_turn(self) -> None:
        self.turns += 1


def _embedder(
    fake: FakeGemini, task: QueryTask = "question answering", pacer: RequestPacer | None = None
) -> GeminiEmbedder:
    return GeminiEmbedder(fake.client(), query_task=task, pacer=pacer or RequestPacer(0))


def test_each_text_is_its_own_content_with_the_document_prefix() -> None:
    fake = FakeGemini()
    vectors = _embedder(fake).embed_documents(["a", "b"])
    assert embed_entries(fake.bodies()[0]) == [
        ("title: none | text: a", None, None),
        ("title: none | text: b", None, None),
    ]
    assert vectors == [[0.0, 1.0], [1.0, 1.0]]


@pytest.mark.parametrize(
    ("task", "sent"),
    [
        ("question answering", "task: question answering | query: Where?"),
        ("search result", "task: search result | query: Where?"),
        ("none", "Where?"),
    ],
)
def test_query_prefix_per_task(task: QueryTask, sent: str) -> None:
    fake = FakeGemini()
    _embedder(fake, task).embed_queries(["Where?"])
    assert embed_entries(fake.bodies()[0]) == [(sent, None, None)]


def test_images_are_sent_as_inline_data_without_text() -> None:
    fake = FakeGemini()
    second = ImageInput(b"\x89PNG-two", "image/png")
    _embedder(fake).embed_images([PNG, second])
    assert embed_entries(fake.bodies()[0]) == [
        (None, PNG.data, "image/png"),
        (None, second.data, "image/png"),
    ]


def test_45_texts_are_sent_as_20_20_5() -> None:
    fake = FakeGemini()
    vectors = _embedder(fake).embed_documents([f"t{i}" for i in range(45)])
    assert fake.batch_sizes() == [20, 20, 5]
    assert [vector[0] for vector in vectors] == [float(i) for i in range(45)]


def test_45_queries_are_sent_as_20_20_5() -> None:
    fake = FakeGemini()
    _embedder(fake).embed_queries([f"q{i}" for i in range(45)])
    assert fake.batch_sizes() == [20, 20, 5]


def test_14_images_are_sent_as_6_6_2() -> None:
    fake = FakeGemini()
    images = [ImageInput(bytes([i]) * 10, "image/png") for i in range(14)]
    vectors = _embedder(fake).embed_images(images)
    assert fake.batch_sizes() == [6, 6, 2]
    assert [vector[0] for vector in vectors] == [float(i) for i in range(14)]


def test_texts_are_split_by_character_budget() -> None:
    fake = FakeGemini()
    _embedder(fake).embed_documents(["x" * 10_000] * 3)
    assert fake.batch_sizes() == [2, 1]


def test_images_are_split_to_stay_under_the_inline_limit() -> None:
    fake = FakeGemini()
    images = [ImageInput(bytes([i]) * 6_000_000, "image/png") for i in range(3)]
    _embedder(fake).embed_images(images)
    assert fake.batch_sizes() == [2, 1]


def test_single_image_over_the_inline_limit_raises_value_error() -> None:
    fake = FakeGemini()
    with pytest.raises(ValueError, match="14000001"):
        _embedder(fake).embed_images([ImageInput(b"x" * 14_000_001, "image/png")])
    assert fake.requests == []


def test_empty_input_sends_nothing() -> None:
    fake = FakeGemini()
    embedder = _embedder(fake)
    assert embedder.embed_documents([]) == []
    assert embedder.embed_queries([]) == []
    assert embedder.embed_images([]) == []
    assert fake.requests == []


def test_wrong_vector_count_raises_provider_response_error() -> None:
    fake = FakeGemini()
    fake.always(reply_json({"embeddings": [{"values": [1.0, 0.0]}]}))
    with pytest.raises(ProviderResponseError, match="1 vectors for 2 inputs"):
        _embedder(fake).embed_documents(["a", "b"])


@pytest.mark.parametrize("values", ["[]", "[1.0, NaN]"])
def test_empty_or_non_finite_vector_raises_provider_response_error(values: str) -> None:
    fake = FakeGemini()
    # Written as text because JSON proper has no NaN; Python's parser, which the SDK uses, does.
    fake.always(reply_text('{"embeddings": [{"values": ' + values + "}]}"))
    with pytest.raises(ProviderResponseError):
        _embedder(fake).embed_documents(["a"])


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


def test_no_task_type_or_dimension_is_sent() -> None:
    fake = FakeGemini()
    embedder = _embedder(fake)
    embedder.embed_documents(["a"])
    embedder.embed_queries(["b"])
    embedder.embed_images([PNG])
    for body in fake.bodies():
        assert not _keys(body) & {"taskType", "task_type", "title", "outputDimensionality"}


def test_unsupported_mime_type_raises_value_error() -> None:
    image = ImageInput(b"x", "image/png")
    # An untyped caller can still pass another type; the frozen field is changed the hard way.
    object.__setattr__(image, "mime_type", "image/gif")
    with pytest.raises(ValueError, match="image/gif"):
        _embedder(FakeGemini()).embed_images([image])


def test_blank_query_raises_value_error() -> None:
    with pytest.raises(ValueError):
        _embedder(FakeGemini()).embed_queries(["  "])


def test_model_id_names_model_and_template() -> None:
    model_id = _embedder(FakeGemini()).model_id
    assert model_id.startswith(f"gemini:{EMBEDDING_MODEL}:doc-")
    assert len(model_id.rsplit("-", 1)[1]) == 8


def test_each_request_waits_for_the_pacer() -> None:
    pacer = _CountingPacer()
    _embedder(FakeGemini(), pacer=pacer).embed_documents([f"t{i}" for i in range(45)])
    assert pacer.turns == 3


def test_404_names_the_embedding_model_constant() -> None:
    fake = FakeGemini()
    fake.always(reply_error(404, "not found", "NOT_FOUND"))
    with pytest.raises(ProviderRequestError, match="EMBEDDING_MODEL in src/mmrag/providers"):
        _embedder(fake).embed_documents(["a"])


def test_requests_are_logged_without_content(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="mmrag")
    _embedder(FakeGemini()).embed_documents(["secret words"])
    records = [record for record in caplog.records if record.getMessage() == "gemini_embed_request"]
    assert len(records) == 1
    assert records[0].__dict__["input_kind"] == "text"
    assert records[0].__dict__["input_count"] == 1
    assert all("secret words" not in str(vars(record)) for record in caplog.records)


def test_indexer_checkpoints_fit_one_request_each() -> None:
    from mmrag.ingest import indexing
    from mmrag.providers import gemini_client, gemini_embedder

    prefix = len(gemini_embedder.format_document(""))
    text_budget = indexing.CHECKPOINT_TEXT_CHARS + indexing.TEXTS_PER_CHECKPOINT * prefix
    assert text_budget <= gemini_embedder.MAX_TEXT_CHARS_PER_REQUEST
    assert indexing.TEXTS_PER_CHECKPOINT <= gemini_embedder.TEXTS_PER_REQUEST
    assert indexing.IMAGES_PER_CHECKPOINT <= gemini_embedder.IMAGES_PER_REQUEST
    assert indexing.CHECKPOINT_IMAGE_BYTES <= gemini_client.MAX_INLINE_BYTES_PER_REQUEST
