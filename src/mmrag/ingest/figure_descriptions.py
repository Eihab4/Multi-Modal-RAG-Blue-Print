"""Hybrid approach: the multimodal LLM writes a searchable description of each figure.

The LLM sees only the figure, never page text, so both approaches start from the same input.
Copying visible text is deliberate: it is how hybrid can match words printed in a figure.
"""

import logging
from collections.abc import Mapping, Sequence

from mmrag.core.errors import REBUILD_ADVICE, EmptyResponseError, IndexMismatchError
from mmrag.core.hashing import sha256_text
from mmrag.core.interfaces import MultimodalLLM
from mmrag.core.schemas import Description, ImageInput, StoredRecord

logger = logging.getLogger(__name__)

DESCRIBE_SYSTEM = (
    "You describe figures from technical documents so that they can be found by search."
)
DESCRIBE_PROMPT = (
    "Describe this figure from a PDF document.\n"
    "1. Say what kind of figure it is: photograph, diagram, chart, drawing or other.\n"
    "2. Copy every piece of visible text exactly as written, including labels, numbers, units "
    "and dates. Mark text that is cut off at the edge of the picture as cut off.\n"
    "3. Describe the visible objects, their colours and where they are relative to each other.\n"
    "4. For a chart, give the axis titles, the axis ranges and the values that are marked.\n"
    "Describe only what is visible. Do not guess what the figure is about. "
    "Write at most 300 words."
)
PROMPT_SHA256 = sha256_text(f"{DESCRIBE_SYSTEM}\n{DESCRIBE_PROMPT}")


def describe_figure(llm: MultimodalLLM, png: bytes, image_sha256: str) -> Description:
    """Ask the LLM for a description; a blocked or cut-off answer is recorded as refused."""
    try:
        response = llm.generate(
            [DESCRIBE_PROMPT, ImageInput(png, "image/png")], system=DESCRIBE_SYSTEM
        )
    except EmptyResponseError as error:
        return _refused(llm.model_id, image_sha256, str(error))
    if response.truncated:
        return _refused(llm.model_id, image_sha256, "the answer was cut off")
    return Description(
        image_sha256=image_sha256,
        llm_model_id=llm.model_id,
        prompt_sha256=PROMPT_SHA256,
        status="described",
        text=response.text.strip(),
        reason=None,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
    )


def _refused(llm_model_id: str, image_sha256: str, reason: str) -> Description:
    logger.warning("description_refused", extra={"image_sha256": image_sha256, "reason": reason})
    return Description(
        image_sha256=image_sha256,
        llm_model_id=llm_model_id,
        prompt_sha256=PROMPT_SHA256,
        status="refused",
        text=None,
        reason=reason,
        input_tokens=None,
        output_tokens=None,
    )


def find_description(
    cache: Sequence[Description], image_sha256: str, llm_model_id: str
) -> Description | None:
    """The cached entry for this image made by this LLM with the current prompt."""
    for entry in cache:
        if (entry.image_sha256, entry.llm_model_id, entry.prompt_sha256) == (
            image_sha256,
            llm_model_id,
            PROMPT_SHA256,
        ):
            return entry
    return None


def refused_image_hashes(cache: Sequence[Description]) -> frozenset[str]:
    """Image hashes the LLM refused to describe."""
    return frozenset(entry.image_sha256 for entry in cache if entry.status == "refused")


def description_texts_by_hash(cache: Sequence[Description]) -> dict[str, str]:
    """Each described text by the SHA-256 that its vector record carries."""
    return {
        sha256_text(entry.text): entry.text
        for entry in cache
        if entry.status == "described" and entry.text is not None
    }


def check_description_model(
    stored: Mapping[str, StoredRecord], cache: Sequence[Description], llm_model_id: str
) -> None:
    """Before any description call: every stored description must come from this LLM and prompt."""
    for record_id, record in stored.items():
        if record.kind != "image_description":
            continue
        makers = [
            entry
            for entry in cache
            if entry.status == "described"
            and entry.text is not None
            and sha256_text(entry.text) == record.content_sha256
        ]
        if not makers:
            raise IndexMismatchError(
                f"The description behind {record_id} is no longer in descriptions.json. "
                f"{REBUILD_ADVICE}"
            )
        if not any(
            (entry.llm_model_id, entry.prompt_sha256) == (llm_model_id, PROMPT_SHA256)
            for entry in makers
        ):
            maker = makers[0]
            raise IndexMismatchError(
                f"The index holds figure descriptions written by {maker.llm_model_id} "
                f"(prompt {maker.prompt_sha256[:8]}), but the LLM is now {llm_model_id} "
                f"(prompt {PROMPT_SHA256[:8]}). Set MMRAG_LLM_MODEL and "
                "MMRAG_GEMINI_THINKING_LEVEL back to keep the index, or rebuild it. "
                f"{REBUILD_ADVICE}"
            )
