"""Text the command line prints. Builds strings only; cli.py prints them."""

from collections.abc import Mapping
from pathlib import Path

from mmrag.app.provider_check import CheckReport
from mmrag.core.schemas import APPROACHES, Approach
from mmrag.evaluate.evaluation import ComparisonResult
from mmrag.evaluate.report import (
    caution_paragraph,
    figure_question_results,
    question_rank,
    summarise_routes,
    text_search_counts,
)
from mmrag.generate.answering import DESCRIPTIONS_SENT, AskResult
from mmrag.ingest.corpus import all_figures
from mmrag.ingest.indexing import IngestSummary
from mmrag.retrieve.retrieval import APPROACH_ROUTE, ROUTE_LABELS, FigureRoute, RankedFigure


def format_ingest_summary(summary: IngestSummary, ready: frozenset[Approach]) -> str:
    """What ingest read, stored, described and reused, and which approaches are ready."""
    lines: list[str] = []
    for document in summary.documents:
        lines.append(
            f"{document.doc_id}: {document.pages} pages, {document.chunks} chunks, "
            f"{document.figures} figures kept, {document.skipped_images} skipped, "
            f"{document.downscaled_images} downscaled"
        )
        if document.reused:
            lines.append("  (unchanged; not read again)")
        if document.chunks == 0:
            lines.append(
                "  no text found on any page (scanned PDF?). mmrag does no OCR; "
                "only its figures are indexed."
            )
    added = summary.records_added
    lines.append(
        "Records added: "
        + ", ".join(
            f"{added.get(kind, 0)} {kind}" for kind in ("text", "image", "image_description")
        )
    )
    lines.append(
        f"Embedding batches: {summary.embedding_batches} "
        "(a provider may split one into several requests)"
    )
    refused = ", ".join(summary.refused_figures) if summary.refused_figures else "none"
    lines.append(
        f"Description calls: {summary.description_calls}; reused from the cache: "
        f"{summary.descriptions_cached}; refused figures: {refused}"
    )
    ordered = [approach for approach in APPROACHES if approach in ready]
    lines.append(f"Ready: {', '.join(ordered)}" if ordered else "Nothing is ready yet.")
    return "\n".join(lines)


_HOW_FIGURES_WERE_FOUND: dict[Approach, str] = {
    "hybrid": "figures found by their descriptions",
    "full": "figures found by their image vectors",
    "combined": "figures found by fusing both rankings",
}
_RANKED_ROUTES: tuple[FigureRoute, ...] = ("description", "image", "combined")
_TABLE_ROWS = 5
_SNIPPET_CHARS = 60


def _count(value: int | None) -> str:
    return "not reported" if value is None else str(value)


def _short_ids(rankings: Mapping[FigureRoute, tuple[RankedFigure, ...]]) -> dict[str, str]:
    ids = {f.figure_id for ranking in rankings.values() for f in ranking}
    documents = {figure_id.split(":", 1)[0] for figure_id in ids}
    if len(documents) == 1:
        return {figure_id: figure_id.split(":", 1)[1] for figure_id in ids}
    return {figure_id: figure_id for figure_id in ids}


def _ranking_table(result: AskResult) -> list[str]:
    rankings = result.retrieval.figure_rankings
    short = _short_ids(rankings)
    sent_route = APPROACH_ROUTE[result.retrieval.approach]
    sent = {figure.figure_id for figure in result.retrieval.figures}
    rows = min(_TABLE_ROWS, max((len(ranking) for ranking in rankings.values()), default=0))
    columns: list[list[str]] = []
    for route in _RANKED_ROUTES:
        ranking = rankings.get(route)
        if ranking is None:
            columns.append([ROUTE_LABELS[route], "not indexed"] + [""] * max(rows - 1, 0))
            continue
        cells = [ROUTE_LABELS[route]]
        for ranked in ranking[:rows]:
            cell = short[ranked.figure_id]
            if route != "combined":
                cell += f" {ranked.score:.2f}"
            if route == sent_route and ranked.figure_id in sent:
                cell += " *"
            cells.append(cell)
        columns.append(cells + [""] * (rows + 1 - len(cells)))
    widths = [max(len(cell) for cell in column) for column in columns]
    lines = []
    for index in range(rows + 1):
        rank = "rank" if index == 0 else str(index)
        cells = [column[index].ljust(width) for column, width in zip(columns, widths, strict=True)]
        lines.append(f"  {rank.ljust(4)}  " + "  ".join(cells).rstrip())
    return lines


def format_ask_result(result: AskResult, *, show_context: bool) -> str:
    """The answer, the shared text passages, how every indexed route ranked the figures."""
    approach = result.retrieval.approach
    lines = [f"Answer ({approach}: {_HOW_FIGURES_WERE_FOUND[approach]})", result.response.text]
    if DESCRIPTIONS_SENT[approach]:
        lines.append("(The LLM also received each sent figure's description: known difference 6.)")
    lines += ["", "Text passages (same for every approach)"]
    for number, retrieved in enumerate(result.retrieval.chunks, start=1):
        snippet = " ".join(retrieved.chunk.text.split())[:_SNIPPET_CHARS]
        lines.append(f"  {number}  p.{retrieved.chunk.page}  {retrieved.score:.3f}  {snippet}")
        if show_context:
            lines.extend(f"       {line}" for line in retrieved.chunk.text.splitlines())
    lines += [
        "",
        "Figure ranking for this question (one query vector, no extra API calls; "
        "scores compare within a column only; * = sent to the LLM)",
        *_ranking_table(result),
        "",
        "Figures sent",
    ]
    if not result.retrieval.figures:
        lines.append("  none")
    for figure, path in zip(result.retrieval.figures, result.figure_paths, strict=True):
        lines.append(f"  {figure.figure_id}  {path}")
        description = result.context.descriptions.get(figure.figure_id)
        if show_context and description is not None:
            lines.append(f"    Description: {description}")
    response = result.response
    lines += [
        "",
        f"Model {result.llm_model_id}; tokens {_count(response.input_tokens)} in, "
        f"{_count(response.output_tokens)} out (incl. thinking)",
    ]
    return "\n".join(lines)


_SHORT_ROUTE_NAMES: dict[FigureRoute, str] = {
    "description": "hybrid",
    "image": "full",
    "combined": "combined",
    "page_adjacency": "page adjacency",
}


def _table(rows: list[list[str]]) -> list[str]:
    """Left-align the first two columns, right-align the rest."""
    columns = max(len(row) for row in rows)
    widths = [max(len(row[i]) for row in rows if i < len(row)) for i in range(columns)]
    lines = []
    for row in rows:
        cells = [
            cell.ljust(widths[i]) if i < 2 else cell.rjust(widths[i]) for i, cell in enumerate(row)
        ]
        lines.append("  " + "  ".join(cells).rstrip())
    return lines


def format_compare_summary(result: ComparisonResult, report_dir: Path) -> str:
    """The rank of the right figure per question and route, hits as fractions, the caution."""
    k = result.limits.top_k_images
    lines = [f"Report: {report_dir / 'report.md'}"]
    summaries = summarise_routes(result)
    if summaries:
        routes = [summary.route for summary in summaries]
        lines += [
            f"Rank of the right figure ({len(all_figures(result.corpus))} figures, {k} sent per "
            "question; 1 = found first; = marks a tie)",
            "hybrid = by description, full = by image, combined = fused, "
            "page adjacency = baseline without figure search",
        ]
        rows = [["question", "evidence", *(_SHORT_ROUTE_NAMES[route] for route in routes)]]
        for item in figure_question_results(result):
            ranks = []
            for route in routes:
                rank = question_rank(item, route)
                ranks.append("-" if rank is None else f"{rank.position}{'=' if rank.tied else ''}")
            rows.append([item.question.id, str(item.question.evidence_type), *ranks])
        baseline = summaries[-1]
        hits = [f"{s.hits_at_k}/{s.n}" for s in summaries]
        rows.append(
            [f"found in top {k}", "", *hits, f"random {round(100 * baseline.chance_hit_at_k)}%"]
        )
        mrr = [f"{s.mean_reciprocal_rank:.2f}" for s in summaries]
        rows.append(["MRR", "", *mrr, f"random {baseline.chance_reciprocal_rank:.2f}"])
        lines += _table(rows)
    elif all_figures(result.corpus):
        lines.append("No question needs a figure, so figure retrieval is not reported.")
    counts = text_search_counts(result)
    if counts is not None:
        lines.append(
            f"Text search (same for every approach): answer passage in top "
            f"{result.limits.top_k_text} for {counts.answer_hits}/{counts.n} questions"
        )
    lines.append(caution_paragraph(result))
    return "\n".join(lines)


def format_check_report(report: CheckReport) -> str:
    """The model ids, then one line per check."""
    lines = [f"Embedding: {report.embedding_model_id}", f"LLM: {report.llm_model_id}"]
    lines += [f"{r.status.upper()}  {r.name}: {r.detail}" for r in report.results]
    return "\n".join(lines)
