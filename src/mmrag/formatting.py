"""Text the command line prints. Builds strings only; cli.py prints them."""

from mmrag.indexing import IngestSummary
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
