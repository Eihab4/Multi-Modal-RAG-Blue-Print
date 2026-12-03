from pathlib import Path
from types import MappingProxyType

import pytest
from fake_services import make_services, two_page_pdf
from fakes import FakeEmbedder, RecordingLLM

from mmrag.core.errors import IndexNotBuiltError
from mmrag.core.hashing import sha256_bytes, sha256_text
from mmrag.core.schemas import Approach, Chunk, Description, Figure, ImageInput, VectorRecord
from mmrag.generate.answering import (
    ANSWER_PROMPT_SHA256,
    ANSWER_SYSTEM,
    DESCRIPTION_TEMPLATE,
    FIGURE_TEMPLATE,
    QUESTION_TEMPLATE,
    TEXT_TEMPLATE,
    AnswerContext,
    answer_cache_key,
    answer_context,
    ask,
    build_answer_parts,
)
from mmrag.ingest.figure_descriptions import PROMPT_SHA256
from mmrag.ingest.indexing import ingest
from mmrag.retrieve.retrieval import Limits, Retrieval, RetrievalRequest, RetrievedChunk

PNG = b"\x89PNG figure"
FIGURE = Figure("d:p2:f1", "d", 2, 1, (0, 0, 100, 100), 10, 10, sha256_bytes(PNG))
CHUNK = Chunk("d:p1:c1", "d", 1, "The pump is red.")


def _retrieval(approach: Approach = "hybrid") -> Retrieval:
    return Retrieval(approach, (RetrievedChunk(CHUNK, 0.9),), (FIGURE,), MappingProxyType({}))


def _context(description: str | None = None, png: bytes = PNG) -> AnswerContext:
    descriptions = {} if description is None else {FIGURE.figure_id: description}
    return AnswerContext(MappingProxyType({FIGURE.figure_id: png}), MappingProxyType(descriptions))


def test_parts_for_full_have_no_description() -> None:
    parts = build_answer_parts("Which part is red?", _retrieval("full"), _context())
    assert parts == [
        "Question: Which part is red?",
        "[Text | d p.1]\nThe pump is red.",
        "[Figure | d p.2]",
        ImageInput(PNG, "image/png"),
    ]


def test_parts_for_hybrid_include_description_before_the_image() -> None:
    parts = build_answer_parts("Q?", _retrieval(), _context("A red pump."))
    assert parts[2:] == [
        "[Figure | d p.2]",
        "Description: A red pump.",
        ImageInput(PNG, "image/png"),
    ]


def test_description_is_found_through_the_record_hash(tmp_path: Path) -> None:
    services = make_services(tmp_path)
    services.workspace.save_descriptions(
        [
            Description(
                FIGURE.png_sha256, "fake:a", PROMPT_SHA256, "described", "Old text.", None, 1, 1
            ),
            Description(
                FIGURE.png_sha256, "fake:b", PROMPT_SHA256, "described", "New text.", None, 1, 1
            ),
        ]
    )
    services.workspace.write_figure(FIGURE, PNG)
    record = VectorRecord(
        "image_description:d:p2:f1",
        "image_description",
        "d:p2:f1",
        sha256_text("New text."),
        [1.0, 0.0],
    )
    services.store.add([record])
    context = answer_context(services, _retrieval(), descriptions=True)
    assert dict(context.descriptions) == {"d:p2:f1": "New text."}
    assert dict(answer_context(services, _retrieval(), descriptions=False).descriptions) == {}


def test_answer_prompt_hash_covers_every_template() -> None:
    joined = "\n".join(
        (ANSWER_SYSTEM, QUESTION_TEMPLATE, TEXT_TEMPLATE, FIGURE_TEMPLATE, DESCRIPTION_TEMPLATE)
    )
    assert sha256_text(joined) == ANSWER_PROMPT_SHA256


def test_cache_key_depends_on_content_not_on_the_approach() -> None:
    def key(approach: Approach, context: AnswerContext, model: str = "fake:llm") -> str:
        return answer_cache_key(model, build_answer_parts("Q?", _retrieval(approach), context))

    with_description = _context("A red pump.")
    assert key("hybrid", with_description) == key("combined", with_description)
    assert key("hybrid", with_description) != key("hybrid", _context())
    assert key("hybrid", _context()) != key("hybrid", _context(png=b"other"))
    assert key("hybrid", _context()) != key("hybrid", _context(), model="fake:other")


def test_ask_before_ingest_raises_index_not_built(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    with pytest.raises(IndexNotBuiltError, match="Nothing is indexed yet"):
        ask(make_services(tmp_path, embedder), "Q?", RetrievalRequest("hybrid", Limits()))
    assert embedder.calls == []


def test_ask_full_after_hybrid_only_ingest_raises_index_not_built(tmp_path: Path) -> None:
    ingest(make_services(tmp_path / "ws"), [two_page_pdf(tmp_path / "doc.pdf")], "hybrid")
    embedder = FakeEmbedder()
    with pytest.raises(IndexNotBuiltError, match="full"):
        ask(make_services(tmp_path / "ws", embedder), "Q?", RetrievalRequest("full", Limits()))
    assert embedder.calls == []


def test_ask_sends_system_and_returns_response(tmp_path: Path) -> None:
    ingest(make_services(tmp_path / "ws"), [two_page_pdf(tmp_path / "doc.pdf")], "combined")
    embedder, llm = FakeEmbedder(), RecordingLLM(["The pump is red [p. 1]."])
    services = make_services(tmp_path / "ws", embedder, llm)
    result = ask(services, " Which part is red? ", RetrievalRequest("hybrid", Limits()))
    assert embedder.calls == [("embed_queries", 1)]
    assert llm.requests[0][1] == ANSWER_SYSTEM
    assert llm.requests[0][0][0] == "Question: Which part is red?"
    assert result.response.text == "The pump is red [p. 1]."
    assert len(result.figure_paths) == 2
    assert all(path.exists() for path in result.figure_paths)


@pytest.mark.parametrize("question", ["   ", "x" * 2001])
def test_blank_or_long_question_raises_value_error(tmp_path: Path, question: str) -> None:
    with pytest.raises(ValueError):
        ask(make_services(tmp_path), question, RetrievalRequest("hybrid", Limits()))
