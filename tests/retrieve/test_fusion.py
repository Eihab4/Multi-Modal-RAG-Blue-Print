from fractions import Fraction

from mmrag.retrieve.fusion import reciprocal_rank_fusion


def test_agreement_beats_a_single_first_place() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]])
    assert fused == [
        ("b", Fraction(1, 62) + Fraction(1, 61)),
        ("a", Fraction(1, 61) + Fraction(1, 63)),
        ("c", Fraction(1, 63) + Fraction(1, 62)),
    ]


def test_missing_item_contributes_nothing() -> None:
    assert reciprocal_rank_fusion([["a", "b"], ["b"]]) == [
        ("b", Fraction(1, 62) + Fraction(1, 61)),
        ("a", Fraction(1, 61)),
    ]


def test_duplicates_count_once() -> None:
    assert reciprocal_rank_fusion([["a", "a", "b"]]) == [
        ("a", Fraction(1, 61)),
        ("b", Fraction(1, 63)),
    ]


def test_ties_are_ordered_by_id() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])
    assert [item for item, _ in fused] == ["a", "b"]
    assert fused[0][1] == fused[1][1]


def test_empty_input_gives_empty_list() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_scores_are_exact_fractions() -> None:
    assert all(isinstance(score, Fraction) for _, score in reciprocal_rank_fusion([["a", "b"]]))
