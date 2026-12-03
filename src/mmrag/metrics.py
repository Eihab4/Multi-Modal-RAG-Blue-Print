"""Evaluation: retrieval metrics with the values a random order would give, and intervals.

Ranks are counted pessimistically: every item scored equal to or above the best relevant item
counts, so a tie never helps the route being measured.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

_Z_95 = 1.959964


@dataclass(frozen=True, slots=True)
class Rank:
    """Where the best relevant item landed."""

    position: int  # 1-based, counted pessimistically
    tied: bool  # another item has exactly the best relevant item's score


def _require_relevant(relevant: Collection[str]) -> None:
    if not relevant:
        raise ValueError("relevant must name at least one item")


def pessimistic_rank(scored: Sequence[tuple[str, float]], relevant: Collection[str]) -> Rank | None:
    """The rank of the best relevant item, or None when no relevant item is ranked."""
    _require_relevant(relevant)
    relevant_scores = [score for item, score in scored if item in relevant]
    if not relevant_scores:
        return None
    best = max(relevant_scores)
    position = sum(1 for _, score in scored if score >= best)
    equal = sum(1 for _, score in scored if score == best)
    return Rank(position, tied=equal > 1)


def hit_at_k(rank: Rank | None, k: int) -> bool:
    """Whether the relevant item is within the first k."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return rank is not None and rank.position <= k


def reciprocal_rank(rank: Rank | None) -> float:
    """1 / rank, or 0 when the relevant item is not ranked."""
    return 0.0 if rank is None else 1.0 / rank.position


def _check_counts(n_items: int, n_relevant: int) -> None:
    if n_items < 1 or n_relevant < 1 or n_relevant > n_items:
        raise ValueError(f"need 1 <= n_relevant <= n_items, got {n_relevant} of {n_items}")


def chance_hit_at_k(n_items: int, n_relevant: int, k: int) -> float:
    """Probability that k items in random order include a relevant one."""
    _check_counts(n_items, n_relevant)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    k = min(k, n_items)
    return 1.0 - math.comb(n_items - n_relevant, k) / math.comb(n_items, k)


def chance_reciprocal_rank(n_items: int, n_relevant: int) -> float:
    """Expected reciprocal rank of the first relevant item in a random order."""
    _check_counts(n_items, n_relevant)
    total = math.comb(n_items, n_relevant)
    return sum(
        math.comb(n_items - position, n_relevant - 1) / total / position
        for position in range(1, n_items - n_relevant + 2)
    )


def wilson_interval(successes: int, total: int, z: float = _Z_95) -> tuple[float, float]:
    """The 95% Wilson score interval of a proportion."""
    if total < 1 or not 0 <= successes <= total:
        raise ValueError(f"need 0 <= successes <= total and total >= 1, got {successes}/{total}")
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
    half /= denominator
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == total else min(1.0, centre + half)
    return low, high


def mixed_rank(
    text_scores: Sequence[float], figure_scores: Mapping[str, float], relevant: Collection[str]
) -> int | None:
    """Rank of the best relevant figure in one list of all chunks and figures by raw score."""
    _require_relevant(relevant)
    scores = [score for item, score in figure_scores.items() if item in relevant]
    if not scores:
        return None
    best = max(scores)
    return sum(1 for score in text_scores if score >= best) + sum(
        1 for score in figure_scores.values() if score >= best
    )


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test over untied pairs; no pairs gives 1."""
    pairs = wins + losses
    if pairs == 0:
        return 1.0
    tail = sum(math.comb(pairs, i) for i in range(min(wins, losses) + 1)) / (1 << pairs)
    return min(1.0, 2 * tail)
