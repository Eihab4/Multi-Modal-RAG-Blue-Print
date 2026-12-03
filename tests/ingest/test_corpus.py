from pathlib import Path

import pytest

from mmrag.core.errors import REBUILD_ADVICE, IndexMismatchError, PdfError
from mmrag.core.hashing import sha256_bytes
from mmrag.core.schemas import Corpus, Document, ExtractedDocument, ExtractedFigure, ExtractedPage
from mmrag.ingest import corpus
from mmrag.ingest.corpus import (
    build_document,
    check_chunking,
    check_pdf_limits,
    empty_corpus,
    find_document,
    make_doc_id,
    merge_document,
)


def _extracted(png: bytes = b"png-bytes") -> ExtractedDocument:
    figure = ExtractedFigure(index=3, bbox=(1, 2, 3, 4), png=png, width_px=10, height_px=20)
    return ExtractedDocument(
        page_count=2,
        pages=(
            ExtractedPage(1, "First page text.", (), skipped_images=1, downscaled_images=0),
            ExtractedPage(2, "", (figure,), skipped_images=0, downscaled_images=1),
        ),
    )


def _document(name: str = "x.pdf", sha: str = "aaa", png: bytes = b"png-bytes") -> Document:
    return build_document(Path(name), _extracted(png), sha).document


@pytest.mark.parametrize(
    ("file_name", "doc_id"),
    [
        ("csb-us-ink-case-study.pdf", "csb-us-ink-case-study"),
        ("My Report (v2).PDF", "my-report-v2"),
        ("__a__b__.pdf", "a-b"),
    ],
)
def test_doc_id_rules(file_name: str, doc_id: str) -> None:
    assert make_doc_id(Path(file_name)) == doc_id


def test_doc_id_without_letters_or_digits_raises_pdf_error() -> None:
    with pytest.raises(PdfError):
        make_doc_id(Path("___.pdf"))


def test_build_document_ids_and_hashes() -> None:
    built = build_document(Path("x.pdf"), _extracted(), "aaa")
    document = built.document
    assert [chunk.chunk_id for chunk in document.chunks] == ["x:p1:c1"]
    assert [figure.figure_id for figure in document.figures] == ["x:p2:f3"]
    assert document.figures[0].png_sha256 == sha256_bytes(b"png-bytes")
    assert built.figure_pngs == {"x:p2:f3": b"png-bytes"}
    assert (document.skipped_images, document.downscaled_images) == (1, 1)


def test_large_file_raises_pdf_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus, "MAX_PDF_BYTES", 10)
    path = tmp_path / "big.pdf"
    path.write_bytes(b"x" * 11)
    with pytest.raises(PdfError):
        check_pdf_limits(path)


def test_missing_file_raises_pdf_error(tmp_path: Path) -> None:
    with pytest.raises(PdfError):
        check_pdf_limits(tmp_path / "absent.pdf")


def test_merge_adds_and_replaces_same_document() -> None:
    merged = merge_document(empty_corpus(), _document())
    merged = merge_document(merged, _document("y.pdf", "bbb"))
    merged = merge_document(merged, _document())
    assert [document.doc_id for document in merged.documents] == ["x", "y"]
    assert find_document(merged, "y") is not None
    assert find_document(merged, "z") is None


def test_merge_changed_document_raises_index_mismatch() -> None:
    merged = merge_document(empty_corpus(), _document())
    with pytest.raises(IndexMismatchError) as raised:
        merge_document(merged, _document(sha="other"))
    assert str(raised.value).endswith(REBUILD_ADVICE)


def test_merge_same_file_under_new_name_raises_index_mismatch() -> None:
    merged = merge_document(empty_corpus(), _document())
    with pytest.raises(IndexMismatchError, match=r"x\.pdf.*y\.pdf|y\.pdf.*x\.pdf"):
        merge_document(merged, _document("y.pdf"))


def test_merge_same_file_with_other_figure_bytes_raises_index_mismatch() -> None:
    merged = merge_document(empty_corpus(), _document())
    with pytest.raises(IndexMismatchError, match="renderer") as raised:
        merge_document(merged, _document(png=b"other-render"))
    assert "x:p2:f3" in str(raised.value)


def test_check_chunking_detects_other_constants() -> None:
    check_chunking(empty_corpus())
    with pytest.raises(IndexMismatchError):
        check_chunking(Corpus(chunk_size=500, chunk_overlap=50, documents=()))
