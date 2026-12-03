"""Full and hybrid approaches: text and image embeddings with gemini-embedding-2.

Facts below come from https://ai.google.dev/gemini-api/docs/embeddings (read 2026-12-03).
"""

import logging
import math
from collections.abc import Sequence

from google import genai
from google.genai import types

from mmrag.core.config import QueryTask
from mmrag.core.errors import ProviderResponseError
from mmrag.core.hashing import sha256_text
from mmrag.core.schemas import ImageInput, Vector
from mmrag.providers import gemini_client
from mmrag.providers.gemini_client import GEMINI_CALL_ERRORS, RequestPacer, to_provider_error

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_MODEL_SETTING = "edit EMBEDDING_MODEL in src/mmrag/providers/gemini_embedder.py"
EMBEDDING_TIMEOUT_SECONDS = 60.0
TEXTS_PER_REQUEST = 20
# Inputs over 8,192 tokens are cut silently, and the documentation does not say whether the
# limit applies per content or per request; about 6,000 tokens at 4 characters per token.
MAX_TEXT_CHARS_PER_REQUEST = 24_000
IMAGES_PER_REQUEST = 6
# The model refuses task_type; these are the documented formats for documents and queries.
DOCUMENT_TEMPLATE = "title: none | text: {text}"
_QUERY_TEMPLATE = "task: {task} | query: {question}"
_MIME_TYPES = frozenset({"image/png", "image/jpeg"})


def format_document(text: str) -> str:
    """The text as Google documents it for retrieval documents."""
    return DOCUMENT_TEMPLATE.format(text=text)


def format_query(question: str, task: QueryTask) -> str:
    """The question as Google documents it for a task; "none" sends the bare question."""
    if task == "none":
        return question
    return _QUERY_TEMPLATE.format(task=task, question=question)


def group_texts(formatted: Sequence[str]) -> list[list[str]]:
    """Groups in order, each within TEXTS_PER_REQUEST texts and MAX_TEXT_CHARS_PER_REQUEST."""
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for text in formatted:
        if len(text) > MAX_TEXT_CHARS_PER_REQUEST:
            raise ValueError(
                f"A text of {len(text)} characters is over the limit of "
                f"{MAX_TEXT_CHARS_PER_REQUEST} for one request."
            )
        if current and (
            len(current) == TEXTS_PER_REQUEST or size + len(text) > MAX_TEXT_CHARS_PER_REQUEST
        ):
            groups.append(current)
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        groups.append(current)
    return groups


def group_images(images: Sequence[ImageInput]) -> list[list[ImageInput]]:
    """Groups in order, each within IMAGES_PER_REQUEST images and the inline byte limit."""
    limit = gemini_client.MAX_INLINE_BYTES_PER_REQUEST
    groups: list[list[ImageInput]] = []
    current: list[ImageInput] = []
    size = 0
    for image in images:
        if len(image.data) > limit:
            raise ValueError(
                f"An image of {len(image.data)} bytes is over the limit of {limit} for one request."
            )
        if current and (len(current) == IMAGES_PER_REQUEST or size + len(image.data) > limit):
            groups.append(current)
            current, size = [], 0
        current.append(image)
        size += len(image.data)
    if current:
        groups.append(current)
    return groups


class GeminiEmbedder:
    """Embeds texts and images with gemini-embedding-2 (implements MultimodalEmbedder)."""

    def __init__(self, client: genai.Client, *, query_task: QueryTask, pacer: RequestPacer) -> None:
        # Keep the client: the SDK closes its HTTP connection when the client is collected.
        self._client = client
        self._query_task = query_task
        self._pacer = pacer

    @property
    def model_id(self) -> str:
        return f"gemini:{EMBEDDING_MODEL}:doc-{sha256_text(DOCUMENT_TEMPLATE)[:8]}"

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._embed_texts([format_document(text) for text in texts])

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        if any(not text.strip() for text in texts):
            raise ValueError("A question to embed is blank.")
        return self._embed_texts([format_query(text, self._query_task) for text in texts])

    def embed_images(self, images: Sequence[ImageInput]) -> list[Vector]:
        for image in images:
            if image.mime_type not in _MIME_TYPES:
                raise ValueError(f"Unsupported image type {image.mime_type}; use PNG or JPEG.")
        vectors: list[Vector] = []
        for group in group_images(images):
            contents = [
                types.Content(
                    parts=[types.Part.from_bytes(data=image.data, mime_type=image.mime_type)]
                )
                for image in group
            ]
            vectors.extend(self._request(contents, "image"))
        return vectors

    def _embed_texts(self, formatted: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for group in group_texts(formatted):
            # Each text is its own Content: a plain list would be merged into one vector.
            contents = [types.Content(parts=[types.Part(text=text)]) for text in group]
            vectors.extend(self._request(contents, "text"))
        return vectors

    def _request(self, contents: list[types.Content], input_kind: str) -> list[Vector]:
        self._pacer.wait_turn()
        logger.debug(
            "gemini_embed_request",
            extra={
                "model_id": self.model_id,
                "input_kind": input_kind,
                "input_count": len(contents),
            },
        )
        try:
            response = self._client.models.embed_content(model=EMBEDDING_MODEL, contents=contents)
        except GEMINI_CALL_ERRORS as error:
            raise to_provider_error(
                error, model=EMBEDDING_MODEL, model_setting=EMBEDDING_MODEL_SETTING
            ) from error
        embeddings = response.embeddings or []
        if len(embeddings) != len(contents):
            raise ProviderResponseError(
                f"{EMBEDDING_MODEL} returned {len(embeddings)} vectors for {len(contents)} inputs."
            )
        vectors: list[Vector] = []
        for embedding in embeddings:
            values = [float(value) for value in embedding.values or []]
            if not values or not all(math.isfinite(value) for value in values):
                raise ProviderResponseError(
                    f"{EMBEDDING_MODEL} returned an empty vector or one with values that are not "
                    "finite."
                )
            vectors.append(values)
        return vectors
