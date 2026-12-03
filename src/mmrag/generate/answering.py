"""Every approach: send the question, chunks and figures to the multimodal LLM.

Hybrid and combined also send each figure's description, as the hybrid approach is defined;
full sends the figure only (known difference 6 in the README).
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from mmrag.core.errors import IndexNotBuiltError
from mmrag.core.hashing import sha256_bytes, sha256_text
from mmrag.core.interfaces import MultimodalLLM
from mmrag.core.schemas import Approach, ImageInput, LLMResponse
from mmrag.core.services import Services
from mmrag.ingest.corpus import check_chunking
from mmrag.ingest.figure_descriptions import description_texts_by_hash
from mmrag.ingest.indexing import ensure_indexed
from mmrag.retrieve.retrieval import Retrieval, RetrievalRequest, retrieve

MAX_QUESTION_CHARS = 2000
ANSWER_SYSTEM = (
    "You answer questions about documents. Use only the context provided: text passages and "
    "figures. Cite the page of every fact as [p. N]. If the context does not contain the "
    "answer, say so."
)
QUESTION_TEMPLATE = "Question: {question}"
TEXT_TEMPLATE = "[Text | {doc_id} p.{page}]\n{text}"
FIGURE_TEMPLATE = "[Figure | {doc_id} p.{page}]"
DESCRIPTION_TEMPLATE = "Description: {text}"
ANSWER_PROMPT_SHA256 = sha256_text(
    "\n".join(
        (ANSWER_SYSTEM, QUESTION_TEMPLATE, TEXT_TEMPLATE, FIGURE_TEMPLATE, DESCRIPTION_TEMPLATE)
    )
)
DESCRIPTIONS_SENT: Mapping[Approach, bool] = MappingProxyType(
    {"hybrid": True, "full": False, "combined": True}
)


@dataclass(frozen=True, slots=True)
class AnswerContext:
    """The figure bytes and the descriptions sent with the retrieved figures."""

    figure_pngs: Mapping[str, bytes]
    descriptions: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class AskResult:
    """What ask retrieved, sent and got back."""

    retrieval: Retrieval
    context: AnswerContext
    response: LLMResponse
    llm_model_id: str
    figure_paths: tuple[Path, ...]


def answer_context(
    services: Services, retrieval: Retrieval, *, descriptions: bool
) -> AnswerContext:
    """Figure bytes, and with descriptions the exact description each figure's record embedded."""
    pngs = {f.figure_id: services.workspace.read_figure(f) for f in retrieval.figures}
    texts: dict[str, str] = {}
    if descriptions:
        by_hash = description_texts_by_hash(services.workspace.load_descriptions())
        stored = services.store.stored()
        for figure in retrieval.figures:
            record = stored.get(f"image_description:{figure.figure_id}")
            if record is not None and record.content_sha256 in by_hash:
                texts[figure.figure_id] = by_hash[record.content_sha256]
    return AnswerContext(MappingProxyType(pngs), MappingProxyType(texts))


def build_answer_parts(
    question: str, retrieval: Retrieval, context: AnswerContext
) -> list[str | ImageInput]:
    """The parts of the answer request, in order."""
    parts: list[str | ImageInput] = [QUESTION_TEMPLATE.format(question=question)]
    for retrieved in retrieval.chunks:
        chunk = retrieved.chunk
        parts.append(TEXT_TEMPLATE.format(doc_id=chunk.doc_id, page=chunk.page, text=chunk.text))
    for figure in retrieval.figures:
        parts.append(FIGURE_TEMPLATE.format(doc_id=figure.doc_id, page=figure.page))
        description = context.descriptions.get(figure.figure_id)
        if description is not None:
            parts.append(DESCRIPTION_TEMPLATE.format(text=description))
        parts.append(ImageInput(context.figure_pngs[figure.figure_id], "image/png"))
    return parts


def answer_cache_key(llm_model_id: str, parts: Sequence[str | ImageInput]) -> str:
    """SHA-256 of the exact request: identical requests share one cached answer."""
    canonical = [
        part
        if isinstance(part, str)
        else {"image_sha256": sha256_bytes(part.data), "mime_type": part.mime_type}
        for part in parts
    ]
    payload = {"llm": llm_model_id, "system": ANSWER_SYSTEM, "parts": canonical}
    return sha256_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    )


def generate_answer(llm: MultimodalLLM, parts: Sequence[str | ImageInput]) -> LLMResponse:
    """Send the answer request; ask and compare both go through here."""
    return llm.generate(parts, system=ANSWER_SYSTEM)


def ask(services: Services, question: str, request: RetrievalRequest) -> AskResult:
    """Answer one question with the approach; checks the index before paying for anything."""
    question = question.strip()
    if not question or len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"A question must have 1 to {MAX_QUESTION_CHARS} characters.")
    corpus = services.workspace.load_corpus()
    if corpus is None:
        raise IndexNotBuiltError("Nothing is indexed yet. Run: mmrag ingest PDF [PDF ...]")
    check_chunking(corpus)
    ensure_indexed(services, corpus, request.approach)
    query = services.embedder.embed_queries([question])[0]
    retrieval = retrieve(services, corpus, query, request)
    context = answer_context(services, retrieval, descriptions=DESCRIPTIONS_SENT[request.approach])
    response = generate_answer(services.llm, build_answer_parts(question, retrieval, context))
    return AskResult(
        retrieval=retrieval,
        context=context,
        response=response,
        llm_model_id=services.llm.model_id,
        figure_paths=tuple(services.workspace.figure_path(f) for f in retrieval.figures),
    )
