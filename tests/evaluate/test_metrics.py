import pytest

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


def test_rank_hit_and_reciprocal_rank() -> None:
    rank = pessimistic_rank([("b", 0.9), ("a", 0.5), ("c", 0.1)], {"a"})
    assert rank == Rank(2, tied=False)
    assert not hit_at_k(rank, 1)
    assert hit_at_k(rank, 2)
    assert reciprocal_rank(rank) == 0.5
    missing = pessimistic_rank([("b", 0.9)], {"a"})
    assert missing is None
    assert not hit_at_k(missing, 5)
    assert reciprocal_rank(missing) == 0.0


def test_ties_count_against_the_relevant_item() -> None:
    assert pessimistic_rank([("a", 1.0), ("b", 1.0)], {"a"}) == Rank(2, tied=True)


def test_several_relevant_items_use_the_best() -> None:
    assert pessimistic_rank([("x", 0.9), ("a", 0.8), ("b", 0.1)], {"a", "b"}) == Rank(2, False)


def test_empty_relevant_raises() -> None:
    with pytest.raises(ValueError):
        pessimistic_rank([("a", 1.0)], set())
    with pytest.raises(ValueError):
        mixed_rank([0.5], {"a": 0.4}, set())


def test_chance_levels_for_one_of_ten() -> None:
    assert chance_hit_at_k(10, 1, 1) == pytest.approx(0.1)
    assert chance_hit_at_k(10, 1, 2) == pytest.approx(0.2)
    assert chance_reciprocal_rank(10, 1) == pytest.approx(0.2928968)


def test_chance_levels_for_two_of_ten() -> None:
    assert chance_hit_at_k(10, 2, 2) == pytest.approx(1 - 28 / 45)


def test_chance_with_fewer_items_than_k() -> None:
    assert chance_hit_at_k(1, 1, 2) == 1.0


@pytest.mark.parametrize(
    ("n_items", "n_relevant", "k"), [(0, 1, 1), (10, 0, 1), (3, 4, 1), (10, 1, 0)]
)
def test_chance_rejects_impossible_inputs(n_items: int, n_relevant: int, k: int) -> None:
    with pytest.raises(ValueError):
        chance_hit_at_k(n_items, n_relevant, k)


def test_wilson_interval_known_values() -> None:
    low, high = wilson_interval(5, 7)
    assert low == pytest.approx(0.359, abs=0.01)
    assert high == pytest.approx(0.918, abs=0.01)
    assert wilson_interval(0, 9)[0] == 0.0
    assert wilson_interval(9, 9)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_mixed_rank_counts_ties_against_the_figure() -> None:
    assert mixed_rank([0.9, 0.5, 0.1], {"a": 0.5, "b": 0.7}, {"a"}) == 4
    assert mixed_rank([0.9], {"b": 0.7}, {"a"}) is None


def test_sign_test_known_values() -> None:
    assert sign_test_p(6, 0) == pytest.approx(0.03125)
    assert sign_test_p(5, 0) == pytest.approx(0.0625)
    assert sign_test_p(8, 1) == pytest.approx(0.0390625)
    assert sign_test_p(3, 3) == 1.0
    assert sign_test_p(0, 0) == 1.0
