import itertools

import numpy as np
import pytest
from paths import SAMPLE_PDF

from mmrag.ingest.chunking import CHUNK_OVERLAP, CHUNK_SIZE, split_page_text
from mmrag.ingest.pdfium_extractor import PdfiumExtractor


def _generated_lines(seed: int, characters: int) -> str:
    rng = np.random.default_rng(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    lines: list[str] = []
    while sum(len(line) + 1 for line in lines) < characters:
        words = [
            "".join(rng.choice(list(letters), size=int(rng.integers(2, 7))))
            for _ in range(int(rng.integers(1, 22)))
        ]
        lines.append(" ".join(words))
    return "\n".join(lines)


@pytest.mark.parametrize("text", ["", "  \n "])
def test_blank_text_gives_no_chunks(text: str) -> None:
    assert split_page_text(text) == []


def test_short_text_is_one_chunk() -> None:
    assert split_page_text("A short page.") == ["A short page."]


def test_chunks_never_exceed_the_size() -> None:
    chunks = split_page_text(_generated_lines(1, 10_000).replace("\n", ". "))
    assert len(chunks) > 1
    assert all(len(chunk) <= CHUNK_SIZE for chunk in chunks)


@pytest.mark.parametrize("seed", range(5))
def test_consecutive_chunks_overlap(seed: int) -> None:
    chunks = split_page_text(_generated_lines(seed, 10_000))
    assert len(chunks) > 1
    for chunk, following in itertools.pairwise(chunks):
        assert any(
            chunk.endswith(following[:k]) and (k == len(following) or following[k] == "\n")
            for k in range(1, CHUNK_OVERLAP + 1)
        )


def test_sample_chunk_count_and_table_rows() -> None:
    pages = PdfiumExtractor().extract(SAMPLE_PDF).pages
    chunks_by_page = {page.number: split_page_text(page.text) for page in pages}
    assert sum(len(chunks) for chunks in chunks_by_page.values()) == 138

    def in_one_chunk(page: int, text: str) -> bool:
        return any(text in " ".join(chunk.split()) for chunk in chunks_by_page[page])

    assert in_one_chunk(18, "Gilsonite (second sample) 97% <75 µm 7.5 235")
    assert in_one_chunk(8, "Open cup flash point 360°F 275°F")
