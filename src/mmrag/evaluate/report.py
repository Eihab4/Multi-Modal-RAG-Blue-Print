"""Evaluation: the comparison report, as Markdown for people and JSON for tools.

It names no winner and prints no count of correct answers: with a few questions about one
document it is a worked example of how to measure.
"""

import json
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from mmrag import __version__
from mmrag.core.workspace import Workspace, write_atomically
from mmrag.evaluate.evaluation import (
    ARM_LABELS,
    ARM_PLAN,
    AnswerArm,
    ComparisonResult,
    QuestionResult,
)
from mmrag.evaluate.metrics import (
    Rank,
    chance_hit_at_k,
    chance_reciprocal_rank,
    hit_at_k,
    mixed_rank,
    pessimistic_rank,
    reciprocal_rank,
    sign_test_p,
    wilson_interval,
)
from mmrag.ingest.corpus import all_figures, chunks_by_id
from mmrag.retrieve.retrieval import APPROACH_ROUTE, ROUTE_LABELS, FigureRoute

KNOWN_DIFFERENCES: tuple[tuple[str, str], ...] = (
    (
        "A figure is found through its description's vector (hybrid) or its own vector (full).",
        "The thing compared.",
    ),
    (
        "The description comes from an LLM with a fixed prompt. Another prompt, model or run "
        "gives other descriptions.",
        "Inherent to hybrid. The prompt is fixed; descriptions used are saved in the report.",
    ),
    (
        "Descriptions copy text that is printed inside a figure, so hybrid can match those words.",
        "Inherent to hybrid. Questions are tagged by evidence type and results split by it.",
    ),
    (
        "Descriptions are embedded with the document format `title: none | text: ...`; figures "
        "are embedded as raw images.",
        "Inherent (the format Google documents for text).",
    ),
    (
        "One query vector, formatted `task: question answering | query: ...`, is used for all "
        "searches. Google documents this format for text targets only.",
        "Same vector, unequal fit: documented for text targets (chunks, descriptions), not for "
        "images. The format is a setting so its effect can be measured.",
    ),
    (
        "At answer time hybrid and combined send each figure's description with the figure; "
        "full sends the figure only.",
        "By definition. Retrieval results are not affected; answers are shown with this stated, "
        "and two ablations measure it.",
    ),
    (
        "A figure the LLM refuses to describe cannot be found by hybrid.",
        "Inherent to hybrid. Listed in the report.",
    ),
    (
        "Chunks, text search, embedding model, LLM, result counts, answer prompt.",
        "Identical.",
    ),
)
KIND_WORDS = frozenset(
    {"photo", "photograph", "drawing", "diagram", "chart", "picture", "figure", "image"}
)
MIXED_LIST_CAUTION = (
    "These numbers show whether one mixed list of text and figures would have kept the right "
    "figure. They are not a quality comparison between the routes: descriptions are text, like "
    "the chunks, while images are not, and a constant score offset between kinds changes these "
    "ranks without changing any figure ranking above."
)
_PAIRED_SENTENCE = (
    "The per-route intervals above must not be compared as a test; these paired counts are the "
    "comparison."
)
_TEXT_ONLY_SENTENCE = (
    "Retrieved text is identical in every approach; these answers differ only through the "
    "figures attached (and, for hybrid and combined, their descriptions)."
)
_FIGURE_ARMS: tuple[AnswerArm, ...] = (
    "hybrid",
    "full",
    "hybrid_no_descriptions",
    "full_with_descriptions",
)


@dataclass(frozen=True, slots=True)
class RouteSummary:
    """Figure retrieval of one route over the questions that need a figure."""

    route: FigureRoute
    n: int
    hits_at_1: int
    hits_at_k: int
    hit_at_1_interval: tuple[float, float]
    hit_at_k_interval: tuple[float, float]
    mean_reciprocal_rank: float  # no interval: not a proportion
    chance_hit_at_1: float
    chance_hit_at_k: float
    chance_reciprocal_rank: float


@dataclass(frozen=True, slots=True)
class PairedCounts:
    """On how many questions each route ranked the right figure higher."""

    first_better: int
    second_better: int
    ties: int
    p_value: float


def figure_question_results(result: ComparisonResult) -> tuple[QuestionResult, ...]:
    """The questions that need a figure (figure only or both)."""
    return tuple(item for item in result.question_results if item.question.needs != "text")


def question_rank(question_result: QuestionResult, route: FigureRoute) -> Rank | None:
    """Where the route ranked the question's relevant figure."""
    ranking = question_result.figure_rankings.get(route)
    if ranking is None:
        return None
    scored = [(figure.figure_id, figure.score) for figure in ranking]
    return pessimistic_rank(scored, question_result.question.relevant_figure_ids)


def _reports_figures(result: ComparisonResult) -> bool:
    return bool(figure_question_results(result)) and bool(all_figures(result.corpus))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _chances(item: QuestionResult, route: FigureRoute, k: int) -> tuple[float, float, float]:
    ranking = item.figure_rankings.get(route, ())
    ranked = {figure.figure_id for figure in ranking}
    relevant = len(ranked & set(item.question.relevant_figure_ids))
    if not ranking or relevant == 0:
        return (0.0, 0.0, 0.0)
    return (
        chance_hit_at_k(len(ranking), relevant, 1),
        chance_hit_at_k(len(ranking), relevant, k),
        chance_reciprocal_rank(len(ranking), relevant),
    )


def summarise_routes(result: ComparisonResult) -> tuple[RouteSummary, ...]:
    """One summary per available route; empty when no figure is asked about or indexed."""
    if not _reports_figures(result):
        return ()
    questions = figure_question_results(result)
    k = result.limits.top_k_images
    summaries = []
    for route in result.available_routes:
        ranks = [question_rank(item, route) for item in questions]
        chances = [_chances(item, route, k) for item in questions]
        hits_1 = sum(hit_at_k(rank, 1) for rank in ranks)
        hits_k = sum(hit_at_k(rank, k) for rank in ranks)
        summaries.append(
            RouteSummary(
                route=route,
                n=len(questions),
                hits_at_1=hits_1,
                hits_at_k=hits_k,
                hit_at_1_interval=wilson_interval(hits_1, len(questions)),
                hit_at_k_interval=wilson_interval(hits_k, len(questions)),
                mean_reciprocal_rank=_mean([reciprocal_rank(rank) for rank in ranks]),
                chance_hit_at_1=_mean([chance[0] for chance in chances]),
                chance_hit_at_k=_mean([chance[1] for chance in chances]),
                chance_reciprocal_rank=_mean([chance[2] for chance in chances]),
            )
        )
    return tuple(summaries)


def compare_pairs(
    result: ComparisonResult, first: FigureRoute, second: FigureRoute
) -> PairedCounts | None:
    """Paired counts over the figure questions; None unless both routes are available."""
    if first not in result.available_routes or second not in result.available_routes:
        return None
    better = Counter[str]()
    for item in figure_question_results(result):
        ranks = [question_rank(item, route) for route in (first, second)]
        positions = [float("inf") if rank is None else rank.position for rank in ranks]
        if positions[0] < positions[1]:
            better["first"] += 1
        elif positions[1] < positions[0]:
            better["second"] += 1
        else:
            better["tie"] += 1
    return PairedCounts(
        first_better=better["first"],
        second_better=better["second"],
        ties=better["tie"],
        p_value=sign_test_p(better["first"], better["second"]),
    )


def caution_paragraph(result: ComparisonResult) -> str:
    """The fixed paragraph that says how much these numbers can carry."""
    documents = result.corpus.documents
    pages = sum(document.page_count for document in documents)
    figures = len(all_figures(result.corpus))
    where = (
        f"one {pages}-page document"
        if len(documents) == 1
        else f"{len(documents)} documents ({pages} pages)"
    )
    sentences = [
        f"These numbers come from {len(result.question_results)} questions about {where} with "
        f"{figures} figures, written by the people who built the system after reading the "
        "document."
    ]
    figure_questions = figure_question_results(result)
    if figure_questions and figures:
        k = result.limits.top_k_images
        chance = _mean(
            [
                chance_hit_at_k(
                    figures, max(1, min(len(q.question.relevant_figure_ids), figures)), k
                )
                for q in figure_questions
            ]
        )
        involve = "question involves" if len(figure_questions) == 1 else "questions involve"
        sentences.append(
            f"{len(figure_questions)} {involve} a figure, so one question is "
            f"{round(100 / len(figure_questions))} percentage points. Picking {k} figures at "
            f"random already finds a relevant one {round(100 * chance)}% of the time. Hybrid "
            "descriptions are LLM output and change between runs; the ones behind these numbers "
            "are in this report."
        )
    sentences.append(
        "Read the tables as a worked example of how to measure, not as evidence that one "
        "approach is better."
    )
    return " ".join(sentences)


def _fraction(hits: int, total: int, interval: tuple[float, float]) -> str:
    return f"{hits}/{total} ({round(100 * interval[0])}-{round(100 * interval[1])}%)"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _rank_cell(rank: Rank | None) -> str:
    if rank is None:
        return "-"
    return f"{rank.position}{'=' if rank.tied else ''}"


def _header(result: ComparisonResult) -> list[str]:
    rows = [
        ("Date", result.started_at.isoformat(timespec="seconds")),
        ("mmrag version", __version__),
        ("Question file SHA-256", result.questions_sha256),
        ("Embedding model", result.embedding_model_id),
        ("LLM", result.llm_model_id),
        ("Query format", result.query_format),
        ("Description prompt SHA-256", result.describe_prompt_sha256),
        ("Answer prompt SHA-256", result.answer_prompt_sha256),
        ("Text chunks sent per question", str(result.limits.top_k_text)),
        ("Figures sent per question", str(result.limits.top_k_images)),
        ("Documents", str(len(result.corpus.documents))),
        ("Chunks", str(sum(len(d.chunks) for d in result.corpus.documents))),
        ("Figures", str(len(all_figures(result.corpus)))),
        ("Refused figures", str(len(result.refused_figures))),
    ]
    return ["# mmrag comparison report", "", "| Setting | Value |", "|---|---|"] + [
        f"| {name} | {_cell(value)} |" for name, value in rows
    ]


@dataclass(frozen=True, slots=True)
class TextSearchCounts:
    """How often the chunks sent held the answer passage, or came from a right page."""

    n: int
    answer_hits: int
    page_hits: int


def text_search_counts(result: ComparisonResult) -> TextSearchCounts | None:
    """Counts over the questions that need text; None when no question does."""
    questions = [item for item in result.question_results if item.question.needs != "figure"]
    if not questions:
        return None
    chunk_map = chunks_by_id(result.corpus)
    answer_hits = page_hits = 0
    for item in questions:
        sent = [
            chunk_map[hit.reference_id] for hit in item.text_ranking[: result.limits.top_k_text]
        ]
        texts = [" ".join(chunk.text.split()) for chunk in sent]
        evidence = [" ".join(e.split()) for e in item.question.evidence_strings]
        answer_hits += any(e in text for e in evidence for text in texts)
        page_hits += any(f"{c.doc_id}:p{c.page}" in item.question.pages for c in sent)
    return TextSearchCounts(len(questions), answer_hits, page_hits)


def _text_section(result: ComparisonResult) -> list[str]:
    lines = ["## Shared text search (identical in every approach)", ""]
    counts = text_search_counts(result)
    if counts is None:
        return [*lines, "No question needs text."]
    n, k = counts.n, result.limits.top_k_text
    return [
        *lines,
        f"For the {n} questions that need text, one of the {k} chunks sent contains an evidence "
        f"string for {counts.answer_hits}/{n} and comes from a right page for "
        f"{counts.page_hits}/{n}.",
    ]


def _figure_section(result: ComparisonResult, summaries: Sequence[RouteSummary]) -> list[str]:
    k = result.limits.top_k_images
    lines = [
        "## Figure retrieval",
        "",
        f"| Route | n | Found first | Found in top {k} | MRR |",
        "|---|---|---|---|---|",
    ]
    for summary in summaries:
        lines.append(
            f"| {ROUTE_LABELS[summary.route]} | {summary.n} | "
            f"{_fraction(summary.hits_at_1, summary.n, summary.hit_at_1_interval)} | "
            f"{_fraction(summary.hits_at_k, summary.n, summary.hit_at_k_interval)} | "
            f"{summary.mean_reciprocal_rank:.2f} |"
        )
    baseline = summaries[-1]
    lines.append(
        f"| random order | | {round(100 * baseline.chance_hit_at_1)}% | "
        f"{round(100 * baseline.chance_hit_at_k)}% | {baseline.chance_reciprocal_rank:.2f} |"
    )
    if "image" not in result.available_routes:
        lines.append(
            f"| full (by image), combined (fused) | not available (text-only embedder "
            f"{result.embedding_model_id}) | | | |"
        )
    lines.append("")
    if "combined" in result.available_routes:
        lines += [
            "Combined orders figures by the sum of their two ranks. It can miss a figure that one "
            f"route alone ranked first, and {summaries[0].n} questions cannot show it is better "
            "or worse than either route.",
            "",
        ]
    return lines + _evidence_split(result) + _kind_naming(result)


def _evidence_split(result: ComparisonResult) -> list[str]:
    k = result.limits.top_k_images
    routes = result.available_routes
    labels = " | ".join(ROUTE_LABELS[route] for route in routes)
    lines = [
        "### By evidence type (counts only)",
        "",
        f"| Evidence type | n | {labels} |",
        "|---|---|" + "---|" * len(routes),
    ]
    groups: dict[str, list[QuestionResult]] = {}
    for item in figure_question_results(result):
        groups.setdefault(str(item.question.evidence_type), []).append(item)
    for evidence_type, items in sorted(groups.items()):
        cells = []
        for route in routes:
            ranks = [question_rank(item, route) for item in items]
            firsts = sum(hit_at_k(rank, 1) for rank in ranks)
            tops = sum(hit_at_k(rank, k) for rank in ranks)
            cells.append(f"first {firsts}/{len(items)}, top {k} {tops}/{len(items)}")
        lines.append(f"| {evidence_type} | {len(items)} | {' | '.join(cells)} |")
    lines.append("")
    if "chart_value" not in groups:
        lines += ["No question in this set asks for a chart value.", ""]
    return lines


def _kind_naming(result: ComparisonResult) -> list[str]:
    naming = [
        item.question.id
        for item in figure_question_results(result)
        if KIND_WORDS & set(re.findall(r"[a-z]+", item.question.question.lower()))
    ]
    if not naming:
        return []
    return [f"Questions that name the kind of figure: {', '.join(naming)}.", ""]


def _rank_table(result: ComparisonResult) -> list[str]:
    routes = result.available_routes
    lines = [
        "## Rank of the right figure per question",
        "",
        "1 = found first; = marks a tie (counted against the route); - = not ranked.",
        "",
        "| Question | Figure kind | Evidence type | "
        + " | ".join(ROUTE_LABELS[route] for route in routes)
        + " |",
        "|---|---|---|" + "---|" * len(routes),
    ]
    for item in figure_question_results(result):
        ranks = " | ".join(_rank_cell(question_rank(item, route)) for route in routes)
        question = item.question
        lines.append(
            f"| {question.id} | {question.figure_kind} | {question.evidence_type} | {ranks} |"
        )
    return [*lines, ""]


def _paired_section(result: ComparisonResult) -> list[str]:
    paired = compare_pairs(result, "description", "image")
    if paired is None:
        return []
    return [
        "## Paired: hybrid against full",
        "",
        f"Hybrid ranked the right figure higher on {paired.first_better}, full on "
        f"{paired.second_better}, equal on {paired.ties}; exact two-sided sign test over the "
        f"untied questions: p = {paired.p_value:.2f}.",
        "",
        _PAIRED_SENTENCE,
        "",
    ]


def _mixed_ranks(item: QuestionResult) -> dict[FigureRoute, int | None]:
    text_scores = [hit.score for hit in item.text_ranking]
    ranks: dict[FigureRoute, int | None] = {}
    for route in ("description", "image"):
        ranking = item.figure_rankings.get(route)
        if ranking is not None:
            scores = {figure.figure_id: figure.score for figure in ranking}
            ranks[route] = mixed_rank(text_scores, scores, item.question.relevant_figure_ids)
    return ranks


def _mixed_section(result: ComparisonResult) -> list[str]:
    sent = result.limits.top_k_text + result.limits.top_k_images
    questions = figure_question_results(result)
    lines = ["## One mixed list (diagnostic)", ""]
    for route in ("description", "image"):
        if route not in result.available_routes:
            continue
        ranks = [_mixed_ranks(item).get(route) for item in questions]
        kept = sum(1 for rank in ranks if rank is not None and rank <= sent)
        lines += [
            f"{ROUTE_LABELS[route]}: in one mixed list of chunks and figures ranked by raw score, "
            f"the right figure would have been within the {sent} items sent for "
            f"{kept}/{len(questions)} questions.",
            "",
        ]
    return [*lines, MIXED_LIST_CAUTION, ""]


def _sent_figures(item: QuestionResult, arm: AnswerArm, k: int) -> tuple[str, ...]:
    route = APPROACH_ROUTE[ARM_PLAN[arm][0]]
    return tuple(figure.figure_id for figure in item.figure_rankings.get(route, ())[:k])


def _answer_lines(item: QuestionResult, arm: AnswerArm, k: int) -> str:
    answer = item.answers[arm]
    sent = ", ".join(_sent_figures(item, arm, k)) or "none"
    cut = " (cut off)" if answer.truncated else ""
    return f"- **{ARM_LABELS[arm]}** (figures sent: {sent}): {answer.text}{cut}"


def _answers_section(result: ComparisonResult) -> list[str]:
    lines = ["## Answers", ""]
    if not any(item.answers for item in result.question_results):
        return [*lines, "Answers were not requested (--retrieval-only).", ""]
    k = result.limits.top_k_images
    for item in result.question_results:
        question = item.question
        lines += [
            f"### {question.id}: {question.question}",
            "",
            f"Reference answer: {question.reference_answer}",
            "",
        ]
        figure_arms = [arm for arm in _FIGURE_ARMS if arm in item.answers]
        other_arms = [arm for arm in item.answers if arm not in figure_arms]
        if question.needs != "text" and len(figure_arms) > 1:
            lines += ["Figure search x figure context:", ""]
            lines += [_answer_lines(item, arm, k) for arm in figure_arms]
            hybrid, full = _sent_figures(item, "hybrid", k), _sent_figures(item, "full", k)
            if "full" in item.answers and hybrid == full:
                lines += ["", "same figures: the answers differ only by the description"]
            lines += [""] + [_answer_lines(item, arm, k) for arm in other_arms]
        else:
            lines += [_answer_lines(item, arm, k) for arm in item.answers]
        if question.needs == "text":
            lines += ["", _TEXT_ONLY_SENTENCE]
        lines.append("")
    return lines


def _figures_section(result: ComparisonResult, figure_links: Mapping[str, str]) -> list[str]:
    lines = ["## Figures and what hybrid searched", ""]
    for figure in all_figures(result.corpus):
        if figure.figure_id in result.refused_figures:
            text = "refused by the LLM (the reason is in descriptions.json)"
        else:
            text = result.descriptions.get(
                figure.figure_id, "not described (hybrid is not indexed)"
            )
        link = figure_links.get(figure.figure_id, "")
        lines += [
            f"### {figure.figure_id} (page {figure.page})",
            "",
            f"![{figure.figure_id}]({link})",
            "",
            text,
            "",
        ]
    return lines


def render_markdown(result: ComparisonResult, figure_links: Mapping[str, str]) -> str:
    """The whole report as Markdown; figure_links maps figure ids to image paths."""
    lines = _header(result)
    lines += ["", "## How to read this", "", caution_paragraph(result), ""]
    lines += [
        "## Known differences between hybrid and full",
        "",
        "| # | Difference | Kind |",
        "|---|---|---|",
    ]
    lines += [
        f"| {n} | {_cell(a)} | {_cell(b)} |" for n, (a, b) in enumerate(KNOWN_DIFFERENCES, start=1)
    ]
    lines += ["", *_text_section(result), ""]
    summaries = summarise_routes(result)
    if summaries:
        lines += _figure_section(result, summaries)
        lines += _rank_table(result) + _paired_section(result) + _mixed_section(result)
    elif not all_figures(result.corpus):
        lines += ["The corpus has no figures, so figure retrieval is not reported.", ""]
    else:
        lines += ["No question needs a figure, so figure retrieval is not reported.", ""]
    if result.refused_figures:
        lines += ["## Refused figures", "", *[f"- {f}" for f in result.refused_figures], ""]
    lines += _answers_section(result) + _figures_section(result, figure_links)
    return "\n".join(lines).rstrip() + "\n"


def _ranks_json(item: QuestionResult) -> dict[str, object]:
    if item.question.needs == "text":
        return {}
    ranks: dict[str, object] = {}
    for route in item.figure_rankings:
        rank = question_rank(item, route)
        ranks[route] = None if rank is None else {"position": rank.position, "tied": rank.tied}
    return ranks


def _question_json(item: QuestionResult) -> dict[str, object]:
    return {
        "id": item.question.id,
        "needs": item.question.needs,
        "ranks": _ranks_json(item),
        "rankings": {
            route: [[figure.figure_id, figure.score] for figure in ranking]
            for route, ranking in item.figure_rankings.items()
        },
        "text_ranking": [[hit.reference_id, hit.score] for hit in item.text_ranking],
        "mixed_ranks": {} if item.question.needs == "text" else _mixed_ranks(item),
        "answers": {arm: asdict(answer) for arm, answer in item.answers.items()},
    }


def render_json(result: ComparisonResult) -> str:
    """Everything in the Markdown report, plus full rankings and per-question details."""
    paired = compare_pairs(result, "description", "image")
    payload = {
        "started_at": result.started_at.isoformat(timespec="seconds"),
        "mmrag_version": __version__,
        "questions_sha256": result.questions_sha256,
        "embedding_model_id": result.embedding_model_id,
        "llm_model_id": result.llm_model_id,
        "query_format": result.query_format,
        "describe_prompt_sha256": result.describe_prompt_sha256,
        "answer_prompt_sha256": result.answer_prompt_sha256,
        "limits": asdict(result.limits),
        "available_routes": list(result.available_routes),
        "caution": caution_paragraph(result),
        "known_differences": [list(row) for row in KNOWN_DIFFERENCES],
        "routes": [asdict(summary) for summary in summarise_routes(result)],
        "paired_hybrid_full": None if paired is None else asdict(paired),
        "refused_figures": list(result.refused_figures),
        "descriptions": dict(result.descriptions),
        "questions": [_question_json(item) for item in result.question_results],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def write_report(workspace: Workspace, result: ComparisonResult, out_dir: Path | None) -> Path:
    """Write report.md and report.json; return the folder."""
    stamp = result.started_at.isoformat(timespec="seconds").replace(":", "-")
    folder = out_dir if out_dir is not None else workspace.reports_dir() / stamp
    links = {
        figure.figure_id: Path(os.path.relpath(workspace.figure_path(figure), folder)).as_posix()
        for figure in all_figures(result.corpus)
    }
    write_atomically(folder / "report.md", render_markdown(result, links).encode("utf-8"))
    write_atomically(folder / "report.json", render_json(result).encode("utf-8"))
    return folder
