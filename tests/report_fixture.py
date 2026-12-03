"""A small ComparisonResult built by hand: 3 figures, 4 questions."""

from dataclasses import replace
from datetime import UTC, datetime
from types import MappingProxyType

from mmrag.core.schemas import Chunk, Corpus, Document, Figure, SearchHit
from mmrag.core.workspace import CachedAnswer
from mmrag.evaluate.evaluation import AnswerArm, ComparisonResult, Question, QuestionResult
from mmrag.retrieve.retrieval import FigureRoute, Limits, RankedFigure

F1, F2, F3 = "d:p1:f1", "d:p2:f1", "d:p3:f1"
CHUNKS = (Chunk("d:p1:c1", "d", 1, "alpha text"), Chunk("d:p2:c1", "d", 2, "beta text"))
FIGURES = tuple(
    Figure(figure_id, "d", page, 1, (0, 0, 10, 10), 10, 10, f"png{page}")
    for page, figure_id in enumerate((F1, F2, F3), start=1)
)
CORPUS = Corpus(1200, 150, (Document("d", "d.pdf", "sha", 3, CHUNKS, FIGURES, 0, 0),))
ALL_ROUTES: tuple[FigureRoute, ...] = ("description", "image", "combined", "page_adjacency")


def question(
    id: str, needs: str, relevant: tuple[str, ...], labels: tuple[str, str] | None
) -> Question:
    return Question.model_validate(
        {
            "id": id,
            "question": f"Question {id} about the drawing?" if id == "f2" else f"Question {id}?",
            "needs": needs,
            "pages": ["d:p1"],
            "evidence_strings": ["alpha"] if needs != "figure" else [],
            "relevant_figure_ids": list(relevant),
            "figure_kind": None if labels is None else labels[0],
            "evidence_type": None if labels is None else labels[1],
            "reference_answer": f"Answer {id}.",
        }
    )


def ranking(*items: tuple[str, float]) -> tuple[RankedFigure, ...]:
    return tuple(RankedFigure(figure_id, score) for figure_id, score in items)


def _rankings(
    description: tuple[str, ...], image: tuple[str, ...]
) -> dict[FigureRoute, tuple[RankedFigure, ...]]:
    return {
        "description": ranking(*zip(description, (0.9, 0.5, 0.1), strict=True)),
        "image": ranking(*zip(image, (0.8, 0.4, 0.2), strict=True)),
        "combined": ranking(*zip(description, (0.03, 0.02, 0.01), strict=True)),
        "page_adjacency": ranking((F1, -1.0), (F2, -2.0), (F3, -2.0)),
    }


def _answers(arms: tuple[AnswerArm, ...]) -> dict[AnswerArm, CachedAnswer]:
    return {arm: CachedAnswer(arm, f"{arm} says yes", 10, 5, arm == "full") for arm in arms}


FIGURE_ARMS: tuple[AnswerArm, ...] = (
    "hybrid",
    "full",
    "combined",
    "hybrid_no_descriptions",
    "full_with_descriptions",
)
TEXT_HITS = (SearchHit("text:d:p1:c1", "d:p1:c1", 0.95), SearchHit("text:d:p2:c1", "d:p2:c1", 0.3))


def comparison() -> ComparisonResult:
    results = (
        QuestionResult(
            question("t1", "text", (), None),
            TEXT_HITS,
            MappingProxyType(_rankings((F1, F2, F3), (F1, F2, F3))),
            MappingProxyType(_answers(("hybrid", "full", "combined"))),
        ),
        QuestionResult(
            question("f1", "figure", (F1,), ("photo", "visual")),
            TEXT_HITS,
            MappingProxyType(_rankings((F1, F2, F3), (F1, F2, F3))),
            MappingProxyType(_answers(FIGURE_ARMS)),
        ),
        QuestionResult(
            question("f2", "figure", (F2,), ("diagram", "printed_text")),
            TEXT_HITS,
            MappingProxyType(_rankings((F1, F2, F3), (F2, F3, F1))),
            MappingProxyType(_answers(FIGURE_ARMS)),
        ),
        QuestionResult(
            question("b1", "both", (F3,), ("chart", "layout")),
            TEXT_HITS,
            MappingProxyType(_rankings((F1, F2, F3), (F3, F1, F2))),
            MappingProxyType(_answers(FIGURE_ARMS)),
        ),
    )
    return ComparisonResult(
        questions_sha256="q" * 64,
        question_results=results,
        corpus=CORPUS,
        refused_figures=(),
        descriptions=MappingProxyType({F1: "A red pump.", F2: "A blue valve.", F3: "A chart."}),
        available_routes=ALL_ROUTES,
        limits=Limits(),
        started_at=datetime(2026, 12, 10, 14, 2, 11, tzinfo=UTC),
        query_format="question answering",
        embedding_model_id="fake:embedder",
        llm_model_id="fake:llm",
        describe_prompt_sha256="d" * 64,
        answer_prompt_sha256="a" * 64,
    )


def retrieval_only() -> ComparisonResult:
    base = comparison()
    stripped = tuple(replace(item, answers=MappingProxyType({})) for item in base.question_results)
    return replace(base, question_results=stripped)
