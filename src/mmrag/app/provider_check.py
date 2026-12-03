"""Every approach: check that the configured providers behave as the code expects.

Four requests through the Protocols only, so it works the same for any provider: two texts,
six images in one call, one query, and one answer about a generated image.
"""

import math
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from mmrag.core.errors import ProviderError
from mmrag.core.interfaces import MultimodalEmbedder, MultimodalLLM, TextEmbedder
from mmrag.core.schemas import ImageInput, LLMResponse, Vector

CHECK_TEXTS = ("The pump is red.", "The valve is blue.")
CHECK_QUERY = "Which part is red?"
CHECK_COLOURS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0),
    (0, 160, 0),
    (0, 0, 255),
    (255, 220, 0),
    (0, 0, 0),
    (255, 255, 255),
)
CHECK_IMAGE_SIDE = 1600
_SMALL_IMAGE_SIDE = 32
_SAME_VECTOR_COSINE = 0.999
_ANSWER_PROMPT = "What colour is this square? Answer in one word."
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

type CheckStatus = Literal["pass", "fail", "skip"]


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One check: its name, whether it passed, and what was seen."""

    name: str
    status: CheckStatus
    detail: str


@dataclass(frozen=True, slots=True)
class CheckReport:
    """Every check run, and the provider error that stopped them, if any."""

    embedding_model_id: str
    llm_model_id: str
    results: tuple[CheckResult, ...]
    stopped_by: ProviderError | None


def solid_png(rgb: tuple[int, int, int], size: int) -> bytes:
    """A square 8-bit RGB PNG of one colour, made with the standard library."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * size
    pixels = zlib.compress(row * size)
    return _PNG_SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def _norm(vector: Vector) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _cosine(first: Vector, second: Vector) -> float:
    return sum(a * b for a, b in zip(first, second, strict=True)) / (_norm(first) * _norm(second))


def _problem(vectors: Sequence[Vector], count: int, dimension: int | None) -> str | None:
    """What is wrong with the vectors, or None."""
    if len(vectors) != count:
        return f"{len(vectors)} vectors for {count} inputs"
    lengths = {len(vector) for vector in vectors}
    if len(lengths) != 1 or 0 in lengths:
        return f"vector lengths {sorted(lengths)}"
    if dimension is not None and lengths != {dimension}:
        return f"dimension {lengths.pop()}, but the texts have {dimension}"
    if not all(math.isfinite(value) for vector in vectors for value in vector):
        return "a value that is not finite"
    if any(_norm(vector) == 0.0 for vector in vectors):
        return "a vector of zeros"
    return None


def _check_texts(vectors: Sequence[Vector]) -> CheckResult:
    name = "embed two texts"
    problem = _problem(vectors, len(CHECK_TEXTS), None)
    if problem is not None:
        return CheckResult(name, "fail", problem)
    if _cosine(vectors[0], vectors[1]) >= _SAME_VECTOR_COSINE:
        return CheckResult(name, "fail", "two different texts got the same vector")
    norms = " and ".join(f"{_norm(vector):.3f}" for vector in vectors)
    return CheckResult(name, "pass", f"dimension {len(vectors[0])}; norms {norms}")


def _check_images(vectors: Sequence[Vector], dimension: int | None) -> CheckResult:
    name = "embed six images in one call"
    problem = _problem(vectors, len(CHECK_COLOURS), dimension)
    if problem is not None:
        return CheckResult(name, "fail", problem)
    highest = max(
        _cosine(vectors[i], vectors[j])
        for i in range(len(vectors))
        for j in range(i + 1, len(vectors))
    )
    detail = f"dimension {len(vectors[0])}; highest cosine between two images {highest:.3f}"
    return CheckResult(name, "pass", detail)


def _check_query(
    vectors: Sequence[Vector], texts: Sequence[Vector], images: Sequence[Vector] | None
) -> CheckResult:
    name = "embed a query"
    dimension = len(texts[0]) if texts else None
    problem = _problem(vectors, 1, dimension)
    if problem is not None:
        return CheckResult(name, "fail", problem)
    if _problem(texts, len(CHECK_TEXTS), None) is not None:
        return CheckResult(name, "fail", "cannot compare: the text check failed")
    red, blue = (_cosine(vectors[0], text) for text in texts)
    detail = f"cosine with {CHECK_TEXTS[0]!r} {red:.3f}, with {CHECK_TEXTS[1]!r} {blue:.3f}"
    if images is not None and _problem(images, len(CHECK_COLOURS), dimension) is None:
        detail += (
            f"; with the red and blue images {_cosine(vectors[0], images[0]):.3f} and "
            f"{_cosine(vectors[0], images[2]):.3f} (information)"
        )
    if red <= blue:
        return CheckResult(name, "fail", f"the query is not closer to the matching text: {detail}")
    return CheckResult(name, "pass", detail)


def _check_answer(response: LLMResponse) -> CheckResult:
    name = "answer about an image"
    if not response.text.strip():
        return CheckResult(name, "fail", "the answer is empty")
    if response.input_tokens is None:
        tokens = "input tokens not reported"
    else:
        tokens = (
            f"input tokens {response.input_tokens} (about 2,300 or more means the image was cut "
            "into 768-pixel tiles of 258 tokens; 1,120 or less means it was capped)"
        )
    output = "not reported" if response.output_tokens is None else str(response.output_tokens)
    return CheckResult(
        name, "pass", f"answer {response.text[:40]!r}; {tokens}; output tokens {output}"
    )


def run_checks(embedder: TextEmbedder, llm: MultimodalLLM) -> CheckReport:
    """Run the four checks; a provider error stops the rest and is reported."""
    results: list[CheckResult] = []
    try:
        texts = embedder.embed_documents(CHECK_TEXTS)
        results.append(_check_texts(texts))
        dimension = len(texts[0]) if texts else None
        images: list[Vector] | None = None
        if isinstance(embedder, MultimodalEmbedder):
            pngs = [solid_png(colour, _SMALL_IMAGE_SIDE) for colour in CHECK_COLOURS]
            images = embedder.embed_images([ImageInput(png, "image/png") for png in pngs])
            results.append(_check_images(images, dimension))
        else:
            results.append(
                CheckResult("embed six images in one call", "skip", "text-only embedder")
            )
        results.append(_check_query(embedder.embed_queries([CHECK_QUERY]), texts, images))
        square = ImageInput(solid_png((255, 0, 0), CHECK_IMAGE_SIDE), "image/png")
        results.append(_check_answer(llm.generate([_ANSWER_PROMPT, square])))
    except ProviderError as error:
        return CheckReport(embedder.model_id, llm.model_id, tuple(results), error)
    return CheckReport(embedder.model_id, llm.model_id, tuple(results), None)
