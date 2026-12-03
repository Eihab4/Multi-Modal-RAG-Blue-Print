"""Text the command line prints. Builds strings only; cli.py prints them."""

from collections.abc import Mapping

from mmrag.answering import DESCRIPTIONS_SENT, AskResult
from mmrag.indexing import IngestSummary
from mmrag.retrieval import APPROACH_ROUTE, ROUTE_LABELS, FigureRoute, RankedFigure
from mmrag.schemas import APPROACHES, Approach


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
