import re
from collections import Counter
from pathlib import Path

import pytest
from paths import REPO_ROOT, SAMPLE_PDF

from mmrag.core.schemas import Corpus
from mmrag.evaluate.evaluation import Question, load_questions, validate_questions
from mmrag.ingest.chunking import split_page_text
from mmrag.ingest.corpus import build_document, empty_corpus, merge_document
from mmrag.ingest.pdfium_extractor import PdfiumExtractor

QUESTIONS = REPO_ROOT / "data" / "eval" / "questions.json"
D = "csb-us-ink-case-study"
CAPTIONS = {
    f"{D}:p3:f1": "Pre-mix room layout",
    f"{D}:p4:f1": "Bag dump station",
    f"{D}:p5:f1": "Overview of the newly installed dust collection system",
    f"{D}:p7:f1": "Dust collector with explosion suppressant",
    f"{D}:p7:f2": "Dust collector inlet with explosion isolation",
    f"{D}:p10:f1": "Burned ductwork over T-306",
    f"{D}:p14:f1": "Annotated Fike system pressure plot",
    f"{D}:p16:f1": "Ductwork sections for sampling",
    f"{D}:p21:f1": "Vacuum cleaning ducts, plugged after less than 2 days of operation",
}
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "that",
        "this",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "many",
        "much",
        "when",
        "where",
        "why",
        "do",
        "does",
        "did",
        "after",
        "before",
        "over",
        "under",
        "than",
        "less",
        "more",
        "as",
        "into",
        "about",
        "there",
        "their",
        "they",
        "he",
        "she",
        "his",
        "her",
        "each",
        "one",
        "two",
        "three",
    ]
)
FIGURE_ONLY_WORDS = (
    "mezzanine",
    "walkway",
    "blue",
    "bolt",
    "flange",
    "keep area clear",
    "11/15/2012",
    "14:50",
    "ruler",
    "30 ms",
)


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    built = build_document(Path(SAMPLE_PDF.name), PdfiumExtractor().extract(SAMPLE_PDF), "sha")
    return merge_document(empty_corpus(), built.document)


def _questions() -> tuple[Question, ...]:
    return load_questions(QUESTIONS).question_set.questions


def _figure_questions() -> list[Question]:
    return [question for question in _questions() if question.needs != "text"]


def _content_words(text: str) -> set[str]:
    words = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in STOP_WORDS:
            continue
        for ending in ("ing", "ed", "es", "s"):
            if word.endswith(ending) and len(word) - len(ending) >= 3:
                word = word[: -len(ending)]
                break
        words.add(word)
    return words


def test_question_file_loads() -> None:
    assert Counter(question.needs for question in _questions()) == {
        "text": 6,
        "figure": 8,
        "both": 1,
    }


def test_question_file_matches_the_sample(corpus: Corpus) -> None:
    validate_questions(load_questions(QUESTIONS).question_set, corpus)


def test_figure_only_facts_are_absent_from_the_text() -> None:
    pages = PdfiumExtractor().extract(SAMPLE_PDF).pages
    chunks = [chunk.lower() for page in pages for chunk in split_page_text(page.text)]
    for word in FIGURE_ONLY_WORDS:
        assert not any(word in chunk for chunk in chunks), word


def test_every_figure_question_has_exactly_one_relevant_figure() -> None:
    assert all(len(question.relevant_figure_ids) == 1 for question in _figure_questions())


def test_no_figure_is_relevant_to_two_figure_only_questions() -> None:
    figure_only = [q.relevant_figure_ids[0] for q in _questions() if q.needs == "figure"]
    assert len(figure_only) == len(set(figure_only))


def test_four_photos_and_four_diagrams_or_charts() -> None:
    kinds = Counter(q.figure_kind for q in _questions() if q.needs == "figure")
    assert kinds["photo"] == 4
    assert kinds["diagram"] + kinds["chart"] == 4


def test_evidence_types_split_four_four_one() -> None:
    types = Counter(question.evidence_type for question in _figure_questions())
    assert types == {"printed_text": 4, "visual": 4, "layout": 1}


def test_figure_questions_share_at_most_one_caption_word() -> None:
    for question in _figure_questions():
        for figure_id in question.relevant_figure_ids:
            shared = _content_words(question.question) & _content_words(CAPTIONS[figure_id])
            assert len(shared) <= 1, (question.id, sorted(shared))
