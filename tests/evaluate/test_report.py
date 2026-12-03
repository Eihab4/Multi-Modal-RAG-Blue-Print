import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest
from report_fixture import CORPUS, F1, F2, F3, comparison, retrieval_only

from mmrag.core.schemas import Corpus
from mmrag.core.workspace import Workspace
from mmrag.evaluate.report import (
    KNOWN_DIFFERENCES,
    compare_pairs,
    render_json,
    render_markdown,
    summarise_routes,
    write_report,
)

LINKS = {F1: "f1.png", F2: "f2.png", F3: "f3.png"}
SECTIONS = [
    "# mmrag comparison report",
    "## How to read this",
    "## Known differences between hybrid and full",
    "## Shared text search (identical in every approach)",
    "## Figure retrieval",
    "## Rank of the right figure per question",
    "## Paired: hybrid against full",
    "## One mixed list (diagnostic)",
    "## Answers",
    "## Figures and what hybrid searched",
]


def test_route_summary_values() -> None:
    summaries = {summary.route: summary for summary in summarise_routes(comparison())}
    description = summaries["description"]
    assert (description.n, description.hits_at_1, description.hits_at_k) == (3, 1, 2)
    assert description.mean_reciprocal_rank == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    image = summaries["image"]
    assert (image.hits_at_1, image.hits_at_k) == (3, 3)
    assert description.chance_hit_at_1 == pytest.approx(1 / 3)
    assert description.chance_hit_at_k == pytest.approx(2 / 3)


def test_ties_are_counted_against_and_marked() -> None:
    markdown = render_markdown(comparison(), LINKS)
    row = next(line for line in markdown.splitlines() if line.startswith("| f2 |"))
    assert row.rstrip(" |").endswith("3=")


def test_chance_is_exact_per_question() -> None:
    base = comparison()
    first = base.question_results[1]
    wider = replace(
        first, question=first.question.model_copy(update={"relevant_figure_ids": (F1, F2)})
    )
    changed = replace(
        base, question_results=(base.question_results[0], wider, *base.question_results[2:])
    )
    before = {s.route: s for s in summarise_routes(base)}["description"].chance_hit_at_1
    after = {s.route: s for s in summarise_routes(changed)}["description"].chance_hit_at_1
    assert after > before


def test_markdown_has_all_sections_in_order() -> None:
    markdown = render_markdown(comparison(), LINKS)
    positions = [markdown.index(section) for section in SECTIONS]
    assert positions == sorted(positions)


def test_markdown_has_no_winner_wording() -> None:
    markdown = render_markdown(comparison(), LINKS)
    for fixed in (
        "not as evidence that one approach is better",
        "cannot show it is better or worse than either route",
    ):
        markdown = markdown.replace(fixed, "")
    for word in ("best", "wins", "winner", "better"):
        assert word not in markdown.lower()


def test_text_metrics_are_printed_once() -> None:
    markdown = render_markdown(comparison(), LINKS)
    assert markdown.count("contains an evidence string for 2/2") == 1


def test_paired_counts_and_sign_test() -> None:
    paired = compare_pairs(comparison(), "description", "image")
    assert paired is not None
    assert (paired.first_better, paired.second_better, paired.ties) == (0, 2, 1)
    assert paired.p_value == pytest.approx(0.5)
    assert "p = 0.50" in render_markdown(comparison(), LINKS)


def test_mixed_rank_section_has_the_caution_sentence() -> None:
    markdown = render_markdown(comparison(), LINKS)
    assert "They are not a quality comparison between the routes" in markdown


def test_report_without_figure_questions() -> None:
    base = comparison()
    only_text = replace(base, question_results=base.question_results[:1])
    markdown = render_markdown(only_text, LINKS)
    assert "No question needs a figure, so figure retrieval is not reported." in markdown
    assert "## Paired" not in markdown
    assert summarise_routes(only_text) == ()


def test_report_with_one_figure_and_top_k_images_two() -> None:
    base = comparison()
    document = replace(CORPUS.documents[0], figures=CORPUS.documents[0].figures[:1])
    one_figure: Corpus = replace(CORPUS, documents=(document,))
    markdown = render_markdown(replace(base, corpus=one_figure), LINKS)
    assert "100% of the time" in markdown


def test_text_only_embedder_report_marks_full_and_combined_unavailable() -> None:
    base = comparison()
    narrowed = replace(base, available_routes=("description", "page_adjacency"))
    markdown = render_markdown(narrowed, LINKS)
    assert "not available (text-only embedder fake:embedder)" in markdown
    assert "## Paired" not in markdown


def test_retrieval_only_report_has_no_answers() -> None:
    markdown = render_markdown(retrieval_only(), LINKS)
    assert "Answers were not requested (--retrieval-only)." in markdown
    assert "says yes" not in markdown


def test_ablations_are_labelled_and_same_figures_are_marked() -> None:
    markdown = render_markdown(comparison(), LINKS)
    assert "ablation: hybrid's figures without descriptions" in markdown
    assert "Figure search x figure context" in markdown
    assert "same figures: the answers differ only by the description" in markdown
    assert "(cut off)" in markdown
    assert "Retrieved text is identical in every approach" in markdown


def test_figures_section_links_each_png_with_its_description() -> None:
    markdown = render_markdown(comparison(), LINKS)
    assert f"![{F1}](f1.png)" in markdown
    assert "A blue valve." in markdown


def test_questions_naming_the_figure_kind_are_listed() -> None:
    assert "Questions that name the kind of figure: f2" in render_markdown(comparison(), LINKS)


def test_json_round_trips_and_has_descriptions_and_rankings() -> None:
    data = json.loads(render_json(comparison()))
    assert data["descriptions"][F2] == "A blue valve."
    assert data["questions"][2]["rankings"]["image"][0] == [F2, 0.8]
    assert data["questions"][1]["mixed_ranks"]["description"] is not None
    assert data["questions"][0]["ranks"] == {}


def test_known_differences_match_the_design() -> None:
    assert len(KNOWN_DIFFERENCES) == 8
    assert KNOWN_DIFFERENCES[4][1].startswith("Same vector, unequal fit")


def test_write_report_writes_both_files(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "ws")
    base = comparison()
    folder = write_report(workspace, base, None)
    assert folder == workspace.reports_dir() / "2026-12-10T14-02-11+00-00"
    markdown = (folder / "report.md").read_text(encoding="utf-8")
    assert "](../../figures/d/p001-f1.png)" in markdown
    assert json.loads((folder / "report.json").read_text(encoding="utf-8"))["questions"]
    custom = write_report(
        workspace, replace(base, descriptions=MappingProxyType({})), tmp_path / "out"
    )
    assert custom == tmp_path / "out"


def test_caution_paragraph_uses_the_singular_for_one_figure_question() -> None:
    base = comparison()
    one = replace(base, question_results=base.question_results[:2])
    assert "1 question involves a figure" in render_markdown(one, LINKS)
