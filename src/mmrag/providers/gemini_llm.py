"""Every approach: the multimodal LLM that describes figures and answers, through Gemini.

Gemini 4 ignores sampling values and counts thinking against an output cap, so neither is
sent (https://ai.google.dev/gemini-api/docs/gemini-4, read 2026-12-03).
"""

import logging
from collections.abc import Sequence

from google import genai
from google.genai import types

from mmrag.core.config import ThinkingLevelName
from mmrag.core.errors import EmptyResponseError, ProviderRequestError
from mmrag.core.schemas import ImageInput, LLMResponse
from mmrag.providers import gemini_client
from mmrag.providers.gemini_client import GEMINI_CALL_ERRORS, RequestPacer, to_provider_error

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL = "gemini-4-hydrogen"
LLM_MODEL_SETTING = "set MMRAG_LLM_MODEL"
_BYTES_PER_MEGABYTE = 1_000_000


class GeminiLLM:
    """Generates text from text and images with a Gemini model (implements MultimodalLLM)."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str,
        thinking_level: ThinkingLevelName | None,
        pacer: RequestPacer,
    ) -> None:
        # Keep the client: the SDK closes its HTTP connection when the client is collected.
        self._client = client
        self._model = model
        self._thinking_level = thinking_level
        self._pacer = pacer

    @property
    def model_id(self) -> str:
        suffix = f":thinking-{self._thinking_level}" if self._thinking_level else ""
        return f"gemini:{self._model}{suffix}"

    def generate(
        self, parts: Sequence[str | ImageInput], *, system: str | None = None
    ) -> LLMResponse:
        if isinstance(parts, str) or not parts:
            raise ValueError("generate needs a non-empty sequence of parts, not a bare string.")
        image_bytes = sum(len(part.data) for part in parts if isinstance(part, ImageInput))
        if image_bytes > gemini_client.MAX_INLINE_BYTES_PER_REQUEST:
            raise ProviderRequestError(
                f"The request holds {image_bytes / _BYTES_PER_MEGABYTE:.1f} MB of images; Gemini "
                "accepts about 14 MB inline. Lower --top-k-images."
            )
        content = types.Content(role="user", parts=[_to_part(part) for part in parts])
        self._pacer.wait_turn()
        try:
            response = self._client.models.generate_content(
                model=self._model, contents=content, config=self._config(system)
            )
        except GEMINI_CALL_ERRORS as error:
            raise to_provider_error(
                error, model=self._model, model_setting=LLM_MODEL_SETTING
            ) from error
        return self._read(response)

    def _config(self, system: str | None) -> types.GenerateContentConfig:
        thinking = None
        if self._thinking_level is not None:
            level = types.ThinkingLevel(self._thinking_level.upper())
            thinking = types.ThinkingConfig(thinking_level=level)
        return types.GenerateContentConfig(system_instruction=system, thinking_config=thinking)

    def _read(self, response: types.GenerateContentResponse) -> LLMResponse:
        candidates = response.candidates or []
        finish = candidates[0].finish_reason if candidates else None
        feedback = response.prompt_feedback
        block = feedback.block_reason if feedback is not None else None
        text = response.text
        if text is None or not text.strip():
            finish_name = finish.value if finish is not None else "not given"
            block_name = block.value if block is not None else "none"
            raise EmptyResponseError(
                f"{self._model} returned no text (finish reason: {finish_name}; "
                f"block reason: {block_name})"
            )
        truncated = finish is not None and finish != types.FinishReason.STOP
        if truncated and finish is not None:
            logger.warning(
                "gemini_response_incomplete",
                extra={"model_id": self.model_id, "finish_reason": finish.value},
            )
        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count if usage is not None else None
        output_counts = (
            []
            if usage is None
            else [
                count
                for count in (usage.candidates_token_count, usage.thoughts_token_count)
                if count is not None
            ]
        )
        output_tokens = sum(output_counts) if output_counts else None
        logger.debug(
            "gemini_generate_completed",
            extra={
                "model_id": self.model_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "finish_reason": finish.value if finish is not None else None,
            },
        )
        return LLMResponse(text.strip(), input_tokens, output_tokens, truncated=truncated)


def _to_part(part: str | ImageInput) -> types.Part:
    if isinstance(part, str):
        return types.Part.from_text(text=part)
    return types.Part.from_bytes(data=part.data, mime_type=part.mime_type)
