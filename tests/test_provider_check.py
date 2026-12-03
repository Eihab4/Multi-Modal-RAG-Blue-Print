import io
from collections.abc import Sequence

import pytest
from fakes import FakeEmbedder, RecordingLLM, TextOnlyEmbedder
from PIL import Image

from mmrag.errors import RateLimitError
from mmrag.provider_check import CHECK_IMAGE_SIDE, CHECK_TEXTS, run_checks, solid_png
from mmrag.schemas import ImageInput, Vector


class ShortEmbedder(FakeEmbedder):
    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return super().embed_documents(texts)[:-1]


class ScaledEmbedder(FakeEmbedder):
    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [[3 * value for value in vector] for vector in super().embed_documents(texts)]


class SameVectorEmbedder(FakeEmbedder):
    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return super().embed_documents(["same"] * len(texts))


class WrongQueryEmbedder(FakeEmbedder):
    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        return super().embed_documents([CHECK_TEXTS[1]] * len(texts))


def _statuses(embedder: FakeEmbedder | TextOnlyEmbedder) -> list[str]:
    return [result.status for result in run_checks(embedder, RecordingLLM()).results]


def test_all_checks_pass_with_fakes() -> None:
    llm = RecordingLLM()
    report = run_checks(FakeEmbedder(), llm)
    assert [result.status for result in report.results] == ["pass"] * 4
    assert report.stopped_by is None
    assert (report.embedding_model_id, report.llm_model_id) == ("fake:embedder", "fake:llm")
    image = llm.requests[0][0][1]
    assert isinstance(image, ImageInput)
    with Image.open(io.BytesIO(image.data)) as opened:
        assert opened.size == (CHECK_IMAGE_SIDE, CHECK_IMAGE_SIDE)


def test_text_only_embedder_skips_the_image_check() -> None:
    embedder = TextOnlyEmbedder()
    assert _statuses(embedder) == ["pass", "skip", "pass", "pass"]
    assert len(embedder.calls) == 2


def test_wrong_vector_count_fails_the_check() -> None:
    assert _statuses(ShortEmbedder())[0] == "fail"


def test_unnormalised_vectors_pass_the_check() -> None:
    report = run_checks(ScaledEmbedder(), RecordingLLM())
    assert report.results[0].status == "pass"
    assert "3.000" in report.results[0].detail


def test_identical_vectors_fail_the_check() -> None:
    assert _statuses(SameVectorEmbedder())[0] == "fail"


def test_query_closer_to_wrong_text_fails_the_check() -> None:
    assert _statuses(WrongQueryEmbedder())[2] == "fail"


def test_provider_error_stops_the_checks() -> None:
    report = run_checks(FakeEmbedder(fail_on_call=2), RecordingLLM())
    assert len(report.results) == 1
    assert isinstance(report.stopped_by, RateLimitError)


@pytest.mark.parametrize("size", [32, 1600])
def test_solid_png_opens_with_pillow(size: int) -> None:
    with Image.open(io.BytesIO(solid_png((0, 128, 255), size))) as image:
        assert image.mode == "RGB"
        assert image.size == (size, size)
        assert image.getpixel((size // 2, size // 2)) == (0, 128, 255)
