"""Providers for tests: a deterministic embedder and a recording LLM."""

import math
import re
from collections.abc import Sequence

from mmrag.core.errors import EmptyResponseError, ProviderError, RateLimitError
from mmrag.core.hashing import sha256_text
from mmrag.core.schemas import ImageInput, LLMResponse, Vector


def _normalise(values: list[float]) -> Vector:
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


def _text_vector(text: str, dimension: int) -> Vector:
    """A bag of words: texts that share words score higher; equal texts score 1.0."""
    values = [0.001] * dimension
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        values[int(sha256_text(word), 16) % dimension] += 1.0
    return _normalise(values)


def _image_vector(data: bytes, dimension: int) -> Vector:
    stream = b""
    counter = 0
    while len(stream) < 2 * dimension:
        stream += sha256_text(f"{counter}:{data.hex()}").encode("ascii")
        counter += 1
    values = [int(stream[2 * i : 2 * i + 2], 16) / 127.5 - 1.0 for i in range(dimension)]
    return _normalise([value if value != 0.0 else 0.001 for value in values])


class _Failing:
    """Counts calls and raises on the configured one."""

    def __init__(self, fail_on_call: int | None, failure: ProviderError | None) -> None:
        self._fail_on_call = fail_on_call
        self._failure = failure
        self._count = 0

    def tick(self) -> None:
        self._count += 1
        if self._count == self._fail_on_call:
            raise self._failure or RateLimitError("fake rate limit")


class TextOnlyEmbedder:
    """Embeds text only, so it is not a MultimodalEmbedder."""

    def __init__(
        self,
        dimension: int = 64,
        *,
        fail_on_call: int | None = None,
        failure: ProviderError | None = None,
    ) -> None:
        self.dimension = dimension
        self.calls: list[tuple[str, int]] = []
        self._failing = _Failing(fail_on_call, failure)

    @property
    def model_id(self) -> str:
        return "fake:text-embedder"

    def _record(self, method: str, count: int) -> None:
        self.calls.append((method, count))
        self._failing.tick()

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self._record("embed_documents", len(texts))
        return [_text_vector(text, self.dimension) for text in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        self._record("embed_queries", len(texts))
        return [_text_vector(text, self.dimension) for text in texts]


class FakeEmbedder(TextOnlyEmbedder):
    """Embeds text and images; implements MultimodalEmbedder."""

    @property
    def model_id(self) -> str:
        return "fake:embedder"

    def embed_images(self, images: Sequence[ImageInput]) -> list[Vector]:
        self._record("embed_images", len(images))
        return [_image_vector(image.data, self.dimension) for image in images]


class ShortEmbedder(FakeEmbedder):
    """Returns one text vector fewer than it was given (a broken provider)."""

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return super().embed_documents(texts)[:-1]


class RecordingLLM:
    """Records every request and answers from a script of replies."""

    def __init__(
        self,
        replies: Sequence[str] | None = None,
        *,
        model_id: str = "fake:llm",
        fail_on_call: int | None = None,
        failure: ProviderError | None = None,
    ) -> None:
        self._model_id = model_id
        self._replies = list(replies or [])
        self._failing = _Failing(fail_on_call, failure)
        self.requests: list[tuple[tuple[str | ImageInput, ...], str | None]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate(
        self, parts: Sequence[str | ImageInput], *, system: str | None = None
    ) -> LLMResponse:
        self.requests.append((tuple(parts), system))
        self._failing.tick()
        reply = self._replies.pop(0) if self._replies else "fake answer"
        if reply == "":
            raise EmptyResponseError("blocked")
        if reply.startswith("TRUNCATED:"):
            return LLMResponse(reply.removeprefix("TRUNCATED:"), 10, 5, truncated=True)
        return LLMResponse(reply, 10, 5)
