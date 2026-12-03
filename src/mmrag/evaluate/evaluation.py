"""Evaluation: compare the approaches on a labelled question set.

Retrieval is the controlled comparison: one query vector per question, every figure ranked by
every route and by a free baseline (page adjacency). Answers come from every approach plus two
ablations for figure questions, so a difference can be traced to the search or to the
description sent with the figure.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from mmrag.core.errors import EmptyResponseError, IndexNotBuiltError, QuestionFileError
from mmrag.core.hashing import sha256_bytes
from mmrag.core.interfaces import MultimodalEmbedder, MultimodalLLM
from mmrag.core.schemas import APPROACHES, Approach, Corpus, ImageInput, SearchHit
from mmrag.core.services import Services
from mmrag.core.workspace import CachedAnswer
from mmrag.generate.answering import (
    ANSWER_PROMPT_SHA256,
    MAX_QUESTION_CHARS,
    answer_cache_key,
    answer_context,
    build_answer_parts,
    generate_answer,
)
from mmrag.ingest.corpus import all_chunks, all_figures, check_chunking, figures_by_id
from mmrag.ingest.figure_descriptions import (
    PROMPT_SHA256,
    description_texts_by_hash,
    refused_image_hashes,
)
from mmrag.ingest.indexing import ensure_indexed
from mmrag.retrieve.retrieval import (
    FigureRoute,
    Limits,
    RankedFigure,
    Retrieval,
    RetrievalRequest,
    rank_all_chunks,
    retrieve,
)

logger = logging.getLogger(__name__)

MAX_QUESTIONS = 500

type Needs = Literal["text", "figure", "both"]
type FigureKind = Literal["photo", "diagram", "chart"]
type EvidenceType = Literal["visual", "printed_text", "layout", "chart_value"]
type AnswerArm = Literal[
    "hybrid", "full", "combined", "hybrid_no_descriptions", "full_with_descriptions"
]

# Which retrieval an arm uses and whether descriptions are sent with the figures.
ARM_PLAN: Mapping[AnswerArm, tuple[Approach, bool]] = MappingProxyType(
    {
        "hybrid": ("hybrid", True),
        "full": ("full", False),
        "combined": ("combined", True),
        "hybrid_no_descriptions": ("hybrid", False),
        "full_with_descriptions": ("full", True),
    }
)
ARM_LABELS: Mapping[AnswerArm, str] = MappingProxyType(
    {
        "hybrid": "hybrid",
        "full": "full",
        "combined": "combined",
        "hybrid_no_descriptions": "ablation: hybrid's figures without descriptions",
        "full_with_descriptions": "ablation: full's figures with descriptions",
    }
)
_ROUTE_ORDER: tuple[FigureRoute, ...] = ("description", "image", "combined", "page_adjacency")


class Question(BaseModel):
    """One labelled question; every field is required in the file."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    question: str
    needs: Needs
    pages: tuple[str, ...]
    evidence_strings: tuple[str, ...]
    relevant_figure_ids: tuple[str, ...]
    figure_kind: FigureKind | None
    evidence_type: EvidenceType | None
    reference_answer: str


class QuestionSet(BaseModel):
    """The question file."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    format_version: Literal[1]
    questions: tuple[Question, ...]


@dataclass(frozen=True, slots=True)
class LoadedQuestions:
    """A question set and the SHA-256 of the file it came from."""

    question_set: QuestionSet
    sha256: str


@dataclass(frozen=True, slots=True)
class CompareOptions:
    """How a comparison runs and what its report records."""

    limits: Limits
    retrieval_only: bool
    started_at: datetime
    query_format: str


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """Everything measured for one question."""

    question: Question
    text_ranking: tuple[SearchHit, ...]
    figure_rankings: Mapping[FigureRoute, tuple[RankedFigure, ...]]
    answers: Mapping[AnswerArm, CachedAnswer]


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """A whole comparison, with the settings needed to report it."""

    questions_sha256: str
    question_results: tuple[QuestionResult, ...]
    corpus: Corpus
    refused_figures: tuple[str, ...]
    descriptions: Mapping[str, str]
    available_routes: tuple[FigureRoute, ...]
    limits: Limits
    started_at: datetime
    query_format: str
    embedding_model_id: str
    llm_model_id: str
    describe_prompt_sha256: str
    answer_prompt_sha256: str


def load_questions(path: Path) -> LoadedQuestions:
    """Read and parse a question file (UTF-8 JSON)."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise QuestionFileError(f"Cannot read the question file {path}: {error}") from error
    try:
        question_set = QuestionSet.model_validate_json(data)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}"
            for problem in error.errors()[:5]
        )
        raise QuestionFileError(f"{path} is not a valid question file: {problems}") from error
    return LoadedQuestions(question_set, sha256_bytes(data))


def _normalised(text: str) -> str:
    return " ".join(text.split())


def validate_questions(question_set: QuestionSet, corpus: Corpus) -> None:
    """Check every label against the corpus before any API call."""
    questions = question_set.questions
    if len(questions) > MAX_QUESTIONS:
        raise QuestionFileError(
            f"The question file has {len(questions)} questions; the limit is {MAX_QUESTIONS}."
        )
    page_keys = {
        f"{document.doc_id}:p{page}"
        for document in corpus.documents
        for page in range(1, document.page_count + 1)
    }
    texts_by_page: dict[str, list[str]] = {}
    for chunk in all_chunks(corpus):
        texts_by_page.setdefault(f"{chunk.doc_id}:p{chunk.page}", []).append(
            _normalised(chunk.text)
        )
    figure_ids = set(figures_by_id(corpus))
    seen: set[str] = set()
    for question in questions:
        if question.id in seen:
            raise QuestionFileError(f"Question {question.id}: the id is used twice.")
        seen.add(question.id)
        _validate_question(question, page_keys, texts_by_page, figure_ids)


def _validate_question(
    question: Question,
    page_keys: set[str],
    texts_by_page: Mapping[str, list[str]],
    figure_ids: set[str],
) -> None:
    def fail(problem: str) -> QuestionFileError:
        return QuestionFileError(f"Question {question.id}: {problem}")

    if not question.question.strip() or len(question.question) > MAX_QUESTION_CHARS:
        raise fail(f"the question must have 1 to {MAX_QUESTION_CHARS} characters.")
    if question.needs in ("text", "both") and not (question.evidence_strings and question.pages):
        raise fail("a text question needs at least one evidence string and one page.")
    has_figure_labels = bool(question.relevant_figure_ids) or question.figure_kind is not None
    has_figure_labels = has_figure_labels or question.evidence_type is not None
    if question.needs == "text" and has_figure_labels:
        raise fail("a text-only question has no relevant figures, figure kind or evidence type.")
    if question.needs in ("figure", "both") and not (
        question.relevant_figure_ids and question.figure_kind and question.evidence_type
    ):
        raise fail("a figure question needs relevant figures, a figure kind and an evidence type.")
    for page in question.pages:
        if page not in page_keys:
            raise fail(f"page {page} is not in the corpus.")
    for figure_id in question.relevant_figure_ids:
        if figure_id not in figure_ids:
            raise fail(
                f"figure {figure_id} is not in the corpus (a wrong id, or the image was skipped "
                "by the size filter; ingest prints the skipped images per page)."
            )
    for evidence in question.evidence_strings:
        wanted = _normalised(evidence)
        texts = [text for page in question.pages for text in texts_by_page.get(page, [])]
        if not any(wanted in text for text in texts):
            raise fail(f"the evidence string {evidence!r} is in no chunk of its pages.")


def answer_arms(question: Question, approaches: Sequence[Approach]) -> tuple[AnswerArm, ...]:
    """The approaches, plus the two ablations for a question that needs a figure."""
    arms: list[AnswerArm] = list(approaches)
    if question.needs != "text":
        if "hybrid" in approaches:
            arms.append("hybrid_no_descriptions")
        if "full" in approaches:
            arms.append("full_with_descriptions")
    return tuple(arms)


def page_adjacency_ranking(
    corpus: Corpus, text_ranking: Sequence[SearchHit]
) -> tuple[RankedFigure, ...]:
    """Figures ordered by the best rank of any chunk on their page: no figure search at all."""
    best: dict[str, int] = {}
    for position, hit in enumerate(text_ranking, start=1):
        page_key = hit.reference_id.rsplit(":", 1)[0]
        best.setdefault(page_key, position)
    missing = len(text_ranking) + 1
    ranked = [
        RankedFigure(f.figure_id, -float(best.get(f"{f.doc_id}:p{f.page}", missing)))
        for f in all_figures(corpus)
    ]
    return tuple(sorted(ranked, key=lambda figure: (-figure.score, figure.figure_id)))


@dataclass(frozen=True, slots=True)
class _Retrieved:
    question: Question
    text_ranking: tuple[SearchHit, ...]
    retrievals: Mapping[Approach, Retrieval]
    figure_rankings: Mapping[FigureRoute, tuple[RankedFigure, ...]]


def _parts(services: Services, item: _Retrieved, arm: AnswerArm) -> list[str | ImageInput]:
    approach, with_descriptions = ARM_PLAN[arm]
    retrieval = item.retrievals[approach]
    context = answer_context(services, retrieval, descriptions=with_descriptions)
    return build_answer_parts(item.question.question, retrieval, context)


def _request_answer(
    llm: MultimodalLLM, key: str, parts: Sequence[str | ImageInput]
) -> CachedAnswer:
    """One answer; a blocked or empty answer is kept too, so it is never paid for again."""
    try:
        response = generate_answer(llm, parts)
    except EmptyResponseError as error:
        return CachedAnswer(key, f"(no answer: {error})", None, None, False)
    return CachedAnswer(
        key, response.text, response.input_tokens, response.output_tokens, response.truncated
    )


def _answer_all(
    services: Services, retrieved: Sequence[_Retrieved]
) -> list[dict[AnswerArm, CachedAnswer]]:
    workspace, llm = services.workspace, services.llm
    cache = workspace.load_answers()
    plans = [
        [
            (arm, answer_cache_key(llm.model_id, _parts(services, item, arm)))
            for arm in answer_arms(item.question, tuple(item.retrievals))
        ]
        for item in retrieved
    ]
    keys = [key for plan in plans for _, key in plan]
    logger.info(
        "compare_answers_planned",
        extra={
            "answers": len(keys),
            "cached": sum(1 for key in keys if key in cache),
            "to_request": len({key for key in keys if key not in cache}),
        },
    )
    results: list[dict[AnswerArm, CachedAnswer]] = []
    for item, plan in zip(retrieved, plans, strict=True):
        requested = 0
        answers: dict[AnswerArm, CachedAnswer] = {}
        for arm, key in plan:
            if key not in cache:
                cache[key] = _request_answer(llm, key, _parts(services, item, arm))
                workspace.save_answers(cache)
                requested += 1
            answers[arm] = cache[key]
        logger.info(
            "compare_question_done",
            extra={"question_id": item.question.id, "answers_requested": requested},
        )
        results.append(answers)
    return results


def run_comparison(
    services: Services, loaded: LoadedQuestions, options: CompareOptions
) -> ComparisonResult:
    """Rank and, unless retrieval_only, answer every question; answers are cached as they come."""
    workspace = services.workspace
    corpus = workspace.load_corpus()
    if corpus is None:
        raise IndexNotBuiltError("Nothing is indexed yet. Run: mmrag ingest PDF [PDF ...]")
    check_chunking(corpus)
    validate_questions(loaded.question_set, corpus)
    multimodal = isinstance(services.embedder, MultimodalEmbedder)
    approaches: tuple[Approach, ...] = APPROACHES if multimodal else ("hybrid",)
    ensure_indexed(services, corpus, "combined" if multimodal else "hybrid")
    questions = loaded.question_set.questions
    logger.info(
        "compare_planned",
        extra={
            "questions": len(questions),
            "approaches": ",".join(approaches),
            "retrieval_only": options.retrieval_only,
        },
    )
    vectors = services.embedder.embed_queries([q.question for q in questions]) if questions else []
    retrieved: list[_Retrieved] = []
    for question, vector in zip(questions, vectors, strict=True):
        text_ranking = tuple(rank_all_chunks(services.store, vector))
        retrievals = {
            approach: retrieve(services, corpus, vector, RetrievalRequest(approach, options.limits))
            for approach in approaches
        }
        rankings = dict(retrievals["hybrid"].figure_rankings)
        rankings["page_adjacency"] = page_adjacency_ranking(corpus, text_ranking)
        retrieved.append(_Retrieved(question, text_ranking, retrievals, MappingProxyType(rankings)))
    answers = (
        [{} for _ in retrieved] if options.retrieval_only else _answer_all(services, retrieved)
    )
    cache = workspace.load_descriptions()
    by_hash = description_texts_by_hash(cache)
    descriptions = {
        record.reference_id: by_hash[record.content_sha256]
        for record in services.store.stored().values()
        if record.kind == "image_description" and record.content_sha256 in by_hash
    }
    refused = refused_image_hashes(cache)
    available: tuple[FigureRoute, ...] = (
        _ROUTE_ORDER if multimodal else ("description", "page_adjacency")
    )
    return ComparisonResult(
        questions_sha256=loaded.sha256,
        question_results=tuple(
            QuestionResult(item.question, item.text_ranking, item.figure_rankings, arm_answers)
            for item, arm_answers in zip(retrieved, answers, strict=True)
        ),
        corpus=corpus,
        refused_figures=tuple(f.figure_id for f in all_figures(corpus) if f.png_sha256 in refused),
        descriptions=MappingProxyType(descriptions),
        available_routes=available,
        limits=options.limits,
        started_at=options.started_at,
        query_format=options.query_format,
        embedding_model_id=services.embedder.model_id,
        llm_model_id=services.llm.model_id,
        describe_prompt_sha256=PROMPT_SHA256,
        answer_prompt_sha256=ANSWER_PROMPT_SHA256,
    )
