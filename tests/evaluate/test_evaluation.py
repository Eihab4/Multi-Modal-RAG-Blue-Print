from datetime import UTC, datetime
from pathlib import Path

import pytest
from fake_services import (
    FIGURE_QUESTION,
    TEXT_QUESTION,
    make_services,
    one_figure_pdf,
    two_page_pdf,
    write_question_file,
)
from fakes import FakeEmbedder, RecordingLLM, TextOnlyEmbedder

from mmrag.core.errors import QuestionFileError, RateLimitError
from mmrag.core.schemas import APPROACHES, Chunk, Corpus, Document, Figure, SearchHit
from mmrag.core.services import Services
from mmrag.evaluate import evaluation
from mmrag.evaluate.evaluation import (
    CompareOptions,
    ComparisonResult,
    answer_arms,
    load_questions,
    page_adjacency_ranking,
    run_comparison,
)
from mmrag.generate.answering import ANSWER_PROMPT_SHA256, ask
from mmrag.ingest.figure_descriptions import PROMPT_SHA256
from mmrag.ingest.indexing import ingest
from mmrag.retrieve.retrieval import Limits, RetrievalRequest

STARTED = datetime(2026, 12, 10, 14, 2, 11, tzinfo=UTC)
OPTIONS = CompareOptions(Limits(), retrieval_only=False, started_at=STARTED, query_format="qa")
RETRIEVAL_ONLY = CompareOptions(
    Limits(), retrieval_only=True, started_at=STARTED, query_format="qa"
)


def _indexed(tmp_path: Path, pdf: Path | None = None, services: Services | None = None) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    root = tmp_path / "ws"
    llm = RecordingLLM(["A red square.", "A blue square."])
    ingest(
        services or make_services(root, llm=llm),
        [pdf or two_page_pdf(tmp_path / "doc.pdf")],
        "combined",
    )
    return root


def _questions(tmp_path: Path, *questions: dict[str, object]) -> Path:
    return write_question_file(tmp_path / "questions.json", list(questions))


def _run(services: Services, path: Path, options: CompareOptions = OPTIONS) -> ComparisonResult:
    return run_comparison(services, load_questions(path), options)


def _error(tmp_path: Path, *questions: dict[str, object]) -> str:
    root = _indexed(tmp_path)
    with pytest.raises(QuestionFileError) as raised:
        _run(make_services(root), _questions(tmp_path, *questions))
    return str(raised.value)


def test_unknown_figure_id_raises_question_file_error(tmp_path: Path) -> None:
    message = _error(tmp_path, {**FIGURE_QUESTION, "relevant_figure_ids": ["doc:p1:f9"]})
    assert "f1" in message
    assert "size filter" in message


def test_missing_evidence_string_raises_question_file_error(tmp_path: Path) -> None:
    message = _error(tmp_path, {**TEXT_QUESTION, "evidence_strings": ["not in the document"]})
    assert "t1" in message


def test_duplicate_ids_raise_question_file_error(tmp_path: Path) -> None:
    assert "t1" in _error(tmp_path, TEXT_QUESTION, TEXT_QUESTION)


def test_invalid_json_raises_question_file_error(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(QuestionFileError):
        load_questions(path)


def test_text_question_with_figure_labels_raises_question_file_error(tmp_path: Path) -> None:
    assert "t1" in _error(tmp_path, {**TEXT_QUESTION, "relevant_figure_ids": ["doc:p1:f1"]})


def test_more_than_500_questions_raises_question_file_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation, "MAX_QUESTIONS", 2)
    questions = [{**TEXT_QUESTION, "id": f"t{i}"} for i in range(3)]
    assert "limit" in _error(tmp_path, *questions)


def test_question_over_the_length_limit_raises_question_file_error(tmp_path: Path) -> None:
    assert "t1" in _error(tmp_path, {**TEXT_QUESTION, "question": "x" * 2001})


def test_validation_happens_before_any_api_call(tmp_path: Path) -> None:
    root = _indexed(tmp_path)
    embedder, llm = FakeEmbedder(), RecordingLLM()
    bad = _questions(tmp_path, {**TEXT_QUESTION, "pages": ["doc:p9"]})
    with pytest.raises(QuestionFileError):
        _run(make_services(root, embedder, llm), bad)
    assert (embedder.calls, llm.requests) == ([], [])


def test_retrieval_only_makes_one_embedding_request_and_no_llm_call(tmp_path: Path) -> None:
    root = _indexed(tmp_path)
    embedder, llm = FakeEmbedder(), RecordingLLM()
    path = _questions(tmp_path, TEXT_QUESTION, FIGURE_QUESTION, {**TEXT_QUESTION, "id": "t2"})
    result = _run(make_services(root, embedder, llm), path, RETRIEVAL_ONLY)
    assert embedder.calls == [("embed_queries", 3)]
    assert llm.requests == []
    assert all(not question.answers for question in result.question_results)


def test_every_route_ranks_every_figure(tmp_path: Path) -> None:
    root = _indexed(tmp_path)
    result = _run(make_services(root), _questions(tmp_path, FIGURE_QUESTION), RETRIEVAL_ONLY)
    rankings = result.question_results[0].figure_rankings
    assert set(rankings) == {"description", "image", "combined", "page_adjacency"}
    for ranking in rankings.values():
        assert sorted(f.figure_id for f in ranking) == ["doc:p1:f1", "doc:p2:f1"]
    assert result.available_routes == ("description", "image", "combined", "page_adjacency")


def test_page_adjacency_orders_figures_by_their_page_rank() -> None:
    figures = (
        Figure("d:p1:f1", "d", 1, 1, (0, 0, 1, 1), 1, 1, "a"),
        Figure("d:p1:f2", "d", 1, 2, (0, 0, 1, 1), 1, 1, "b"),
        Figure("d:p2:f1", "d", 2, 1, (0, 0, 1, 1), 1, 1, "c"),
        Figure("d:p3:f1", "d", 3, 1, (0, 0, 1, 1), 1, 1, "e"),
    )
    chunks = (Chunk("d:p1:c1", "d", 1, "x"), Chunk("d:p2:c1", "d", 2, "y"))
    corpus = Corpus(1200, 150, (Document("d", "d.pdf", "s", 3, chunks, figures, 0, 0),))
    hits = [SearchHit("text:d:p2:c1", "d:p2:c1", 0.9), SearchHit("text:d:p1:c1", "d:p1:c1", 0.5)]
    ranking = page_adjacency_ranking(corpus, hits)
    assert [f.figure_id for f in ranking] == ["d:p2:f1", "d:p1:f1", "d:p1:f2", "d:p3:f1"]
    assert ranking[1].score == ranking[2].score == -2.0
    assert ranking[3].score == -3.0


def test_figure_questions_get_the_two_ablations_and_text_questions_do_not() -> None:
    text, figure = (evaluation.Question.model_validate(q) for q in (TEXT_QUESTION, FIGURE_QUESTION))
    assert answer_arms(text, APPROACHES) == ("hybrid", "full", "combined")
    assert answer_arms(figure, APPROACHES) == (
        "hybrid",
        "full",
        "combined",
        "hybrid_no_descriptions",
        "full_with_descriptions",
    )
    assert answer_arms(figure, ("hybrid",)) == ("hybrid", "hybrid_no_descriptions")


def test_identical_requests_are_answered_once(tmp_path: Path) -> None:
    root = _indexed(tmp_path, one_figure_pdf(tmp_path / "doc.pdf"))
    llm = RecordingLLM()
    result = _run(make_services(root, llm=llm), _questions(tmp_path, FIGURE_QUESTION))
    assert len(result.question_results[0].answers) == 5
    assert len(llm.requests) == 2


def test_answers_are_cached_and_reused(tmp_path: Path) -> None:
    root = _indexed(tmp_path)
    path = _questions(tmp_path, TEXT_QUESTION, FIGURE_QUESTION)
    first = _run(make_services(root), path)
    llm = RecordingLLM()
    second = _run(make_services(root, llm=llm), path)
    assert llm.requests == []
    assert second.question_results[1].answers == first.question_results[1].answers


def test_answers_survive_rebuild(tmp_path: Path) -> None:
    pdf = two_page_pdf(tmp_path / "doc.pdf")
    root = _indexed(tmp_path, pdf)
    path = _questions(tmp_path, FIGURE_QUESTION)
    _run(make_services(root), path)
    make_services(root).workspace.reset()
    ingest(make_services(root, llm=RecordingLLM()), [pdf], "combined")
    llm = RecordingLLM()
    _run(make_services(root, llm=llm), path)
    assert llm.requests == []


def test_stopped_comparison_resumes(tmp_path: Path) -> None:
    path = _questions(tmp_path, TEXT_QUESTION, FIGURE_QUESTION)
    reference = RecordingLLM()
    _run(make_services(_indexed(tmp_path / "a"), llm=reference), path)
    root = _indexed(tmp_path / "b")
    with pytest.raises(RateLimitError):
        _run(make_services(root, llm=RecordingLLM(fail_on_call=3)), path)
    resumed = RecordingLLM()
    _run(make_services(root, llm=resumed), path)
    assert len(resumed.requests) == len(reference.requests) - 2


def test_compare_with_text_only_embedder_reports_hybrid_and_baseline_only(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    llm = RecordingLLM(["A red square.", "A blue square."])
    ingest(
        make_services(root, TextOnlyEmbedder(), llm), [two_page_pdf(tmp_path / "doc.pdf")], "hybrid"
    )
    result = _run(make_services(root, TextOnlyEmbedder()), _questions(tmp_path, FIGURE_QUESTION))
    assert result.available_routes == ("description", "page_adjacency")
    assert tuple(result.question_results[0].answers) == ("hybrid", "hybrid_no_descriptions")


def test_comparison_uses_the_same_request_as_ask(tmp_path: Path) -> None:
    root = _indexed(tmp_path)
    asked = RecordingLLM()
    ask(
        make_services(root, llm=asked),
        str(TEXT_QUESTION["question"]),
        RetrievalRequest("hybrid", Limits()),
    )
    compared = RecordingLLM()
    _run(make_services(root, llm=compared), _questions(tmp_path, TEXT_QUESTION))
    assert asked.requests[0] in compared.requests


def test_result_carries_descriptions_and_settings(tmp_path: Path) -> None:
    root = _indexed(tmp_path)
    result = _run(make_services(root), _questions(tmp_path, FIGURE_QUESTION), RETRIEVAL_ONLY)
    assert result.descriptions == {"doc:p1:f1": "A red square.", "doc:p2:f1": "A blue square."}
    assert result.started_at == STARTED
    assert result.query_format == "qa"
    assert (result.embedding_model_id, result.llm_model_id) == ("fake:embedder", "fake:llm")
    assert (result.describe_prompt_sha256, result.answer_prompt_sha256) == (
        PROMPT_SHA256,
        ANSWER_PROMPT_SHA256,
    )
    assert result.limits == Limits()
    assert result.refused_figures == ()


def test_blocked_answer_is_recorded_and_not_requested_again(tmp_path: Path) -> None:
    root = _indexed(tmp_path, one_figure_pdf(tmp_path / "doc.pdf"))
    path = _questions(tmp_path, TEXT_QUESTION)
    result = _run(make_services(root, llm=RecordingLLM([""])), path)
    assert result.question_results[0].answers["hybrid"].text == "(no answer: blocked)"
    llm = RecordingLLM()
    _run(make_services(root, llm=llm), path)
    assert llm.requests == []
