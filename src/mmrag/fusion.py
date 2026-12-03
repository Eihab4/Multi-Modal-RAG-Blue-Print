"""Combined approach: merge rankings with Reciprocal Rank Fusion, computed exactly.

Cormack, Clarke and Buettcher, SIGIR 2009. With two rankings this orders items by the sum of
1 / (k + rank): it rewards agreement and is not a union, so an item one ranking alone placed
first can still end up below items both rankings placed well.
"""

from collections.abc import Sequence
from fractions import Fraction

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = RRF_K
) -> list[tuple[str, Fraction]]:
    """Fused scores, highest first, ties by id; an id repeated in one ranking counts once."""
    scores: dict[str, Fraction] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, Fraction(0)) + Fraction(1, k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
