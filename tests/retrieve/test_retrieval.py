import math
from pathlib import Path

import pytest
from fake_services import make_services

from mmrag.core.errors import IndexNotBuiltError
from mmrag.core.hashing import sha256_text
from mmrag.core.schemas import Approach, Chunk, Corpus, Document, Figure, RecordKind, VectorRecord
from mmrag.core.services import Services
from mmrag.retrieve.fusion import reciprocal_rank_fusion
from mmrag.retrieve.retrieval import ROUTE_LABELS, Limits, RetrievalRequest, retrieve

QUERY = [1.0, 0.0, 0.0, 0.0]
IDS = ["a", "b", "c", "d", "e"]


def _vector(score: float) -> list[float]:
    """A unit vector whose cosine with QUERY is the score."""
    return [score, math.sqrt(1.0 - score * score), 0.0, 0.0]


def _corpus() -> Corpus:
    chunks = (Chunk("d:p1:c1", "d", 1, "one"), Chunk("d:p2:c1", "d", 2, "two"))
    figures = tuple(
        Figure(f"d:p{page}:f1", "d", page, 1, (0, 0, 100, 100), 10, 10, f"png-{name}")
        for page, name in enumerate(IDS, start=1)
    )
    document = Document("d", "d.pdf", "sha", 5, chunks, figures, 0, 0)
    return Corpus(1200, 150, (document,))


def _services(
    tmp_path: Path, description: list[float] | None, image: list[float] | None
) -> Services:
    services = make_services(tmp_path)
    records = [
        VectorRecord("text:d:p1:c1", "text", "d:p1:c1", sha256_text("one"), _vector(0.9)),
        VectorRecord("text:d:p2:c1", "text", "d:p2:c1", sha256_text("two"), _vector(0.2)),
    ]
    for kind, scores in (("image_description", description), ("image", image)):
        if scores is None:
            continue
        record_kind: RecordKind = "image_description" if kind == "image_description" else "image"
        for page, score in enumerate(scores, start=1):
            figure_id = f"d:p{page}:f1"
            records.append(
                VectorRecord(f"{kind}:{figure_id}", record_kind, figure_id, "h", _vector(score))
            )
    services.store.add(records)
    return services


def _ids(services: Services, approach: Approach, top_k_images: int = 2) -> list[str]:
    request = RetrievalRequest(approach, Limits(top_k_images=top_k_images))
    return [f.figure_id for f in retrieve(services, _corpus(), QUERY, request).figures]


DESCRIPTION = [0.9, 0.8, 0.7, 0.6, 0.5]
IMAGE = [0.5, 0.6, 0.9, 0.8, 0.7]


def test_text_results_are_identical_across_approaches(tmp_path: Path) -> None:
    services = _services(tmp_path, DESCRIPTION, IMAGE)
    results = [
        retrieve(services, _corpus(), QUERY, RetrievalRequest(approach, Limits())).chunks
        for approach in ("hybrid", "full", "combined")
    ]
    assert results[0] == results[1] == results[2]
    assert [c.chunk.chunk_id for c in results[0]] == ["d:p1:c1", "d:p2:c1"]


def test_hybrid_ranks_by_description_and_full_by_image(tmp_path: Path) -> None:
    services = _services(tmp_path, DESCRIPTION, IMAGE)
    assert _ids(services, "hybrid") == ["d:p1:f1", "d:p2:f1"]
    assert _ids(services, "full") == ["d:p3:f1", "d:p4:f1"]


def test_combined_fuses_complete_rankings(tmp_path: Path) -> None:
    services = _services(tmp_path, DESCRIPTION, IMAGE)
    description_order = [f"d:p{i}:f1" for i in (1, 2, 3, 4, 5)]
    image_order = [f"d:p{i}:f1" for i in (3, 4, 5, 2, 1)]
    expected = [item for item, _ in reciprocal_rank_fusion([description_order, image_order])]
    assert expected[:2] == ["d:p3:f1", "d:p1:f1"]
    assert _ids(services, "combined", top_k_images=5) == expected
    assert _ids(services, "combined") == expected[:2]


def test_every_indexed_route_is_ranked_whatever_the_approach(tmp_path: Path) -> None:
    services = _services(tmp_path, DESCRIPTION, IMAGE)
    retrieval = retrieve(services, _corpus(), QUERY, RetrievalRequest("hybrid", Limits()))
    assert set(retrieval.figure_rankings) == {"description", "image", "combined"}
    for ranking in retrieval.figure_rankings.values():
        assert sorted(f.figure_id for f in ranking) == sorted(f"d:p{i}:f1" for i in range(1, 6))
    assert retrieval.figure_rankings["image"][0].score == pytest.approx(0.9)
    assert [f.figure_id for f in retrieval.figures] == ["d:p1:f1", "d:p2:f1"]


def test_unindexed_routes_are_absent(tmp_path: Path) -> None:
    services = _services(tmp_path, DESCRIPTION, None)
    retrieval = retrieve(services, _corpus(), QUERY, RetrievalRequest("hybrid", Limits()))
    assert set(retrieval.figure_rankings) == {"description"}


def test_retrieve_checks_the_index(tmp_path: Path) -> None:
    services = _services(tmp_path, DESCRIPTION, None)
    with pytest.raises(IndexNotBuiltError):
        retrieve(services, _corpus(), QUERY, RetrievalRequest("full", Limits()))


@pytest.mark.parametrize("value", [0, 21])
def test_limits_out_of_range_raise_value_error(value: int) -> None:
    with pytest.raises(ValueError):
        Limits(top_k_text=value)
    with pytest.raises(ValueError):
        Limits(top_k_images=value)


def test_route_labels_name_the_approach_first() -> None:
    assert ROUTE_LABELS["description"] == "hybrid (by description)"
    assert ROUTE_LABELS["image"] == "full (by image)"
    assert ROUTE_LABELS["combined"] == "combined (fused)"
    assert ROUTE_LABELS["page_adjacency"].startswith("page adjacency")


def _ids_with_minimum(services: Services, approach: Approach, minimum: float) -> list[str]:
    request = RetrievalRequest(approach, Limits(top_k_images=5), min_figure_score=minimum)
    return [f.figure_id for f in retrieve(services, _corpus(), QUERY, request).figures]


@pytest.mark.parametrize(
    ("approach", "expected"),
    [
        ("hybrid", ["d:p1:f1", "d:p2:f1"]),
        ("full", ["d:p3:f1", "d:p4:f1"]),
    ],
)
def test_min_figure_score_drops_figures_below_it_on_the_approach_route(
    tmp_path: Path, approach: Approach, expected: list[str]
) -> None:
    services = _services(tmp_path, DESCRIPTION, IMAGE)
    assert _ids_with_minimum(services, approach, 0.75) == expected


def test_min_figure_score_keeps_a_combined_figure_that_reaches_it_on_either_route(
    tmp_path: Path,
) -> None:
    services = _services(tmp_path, DESCRIPTION, IMAGE)
    assert set(_ids_with_minimum(services, "combined", 0.75)) == {
        "d:p1:f1",
        "d:p2:f1",
        "d:p3:f1",
        "d:p4:f1",
    }


def test_min_figure_score_can_leave_no_figure(tmp_path: Path) -> None:
    services = _services(tmp_path, DESCRIPTION, IMAGE)
    assert _ids_with_minimum(services, "hybrid", 0.95) == []


def test_without_min_figure_score_the_top_figures_are_always_sent(tmp_path: Path) -> None:
    services = _services(tmp_path, DESCRIPTION, IMAGE)
    assert _ids(services, "hybrid", top_k_images=5) == [f"d:p{page}:f1" for page in range(1, 6)]


@pytest.mark.parametrize("minimum", [-1.5, 1.01])
def test_min_figure_score_outside_minus_one_to_one_is_refused(minimum: float) -> None:
    with pytest.raises(ValueError, match="min_figure_score"):
        RetrievalRequest("hybrid", Limits(), min_figure_score=minimum)
