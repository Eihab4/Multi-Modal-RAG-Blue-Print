import io
import logging
from pathlib import Path

import pytest
from pdf_builder import (
    BLUE,
    RED,
    WHITE,
    PdfPageSpec,
    build_locked_pdf,
    build_pdf,
    centre_colour,
    place_image,
    show_text,
    solid_image,
    write_pdf,
)
from PIL import Image

from mmrag.core.errors import PdfError
from mmrag.core.schemas import ExtractedDocument
from mmrag.ingest import pdfium_extractor
from mmrag.ingest.pdfium_extractor import PdfiumExtractor, normalise_page_text


def _extract(tmp_path: Path, pages: list[PdfPageSpec]) -> ExtractedDocument:
    return PdfiumExtractor().extract(write_pdf(tmp_path / "doc.pdf", pages))


def _image_page(*rects: tuple[float, float, float, float]) -> PdfPageSpec:
    content = "".join(place_image("Im1", rect) for rect in rects)
    return PdfPageSpec(content=content, images=(("Im1", solid_image(RED)),))


def test_text_is_extracted_per_page(tmp_path: Path) -> None:
    pages = [
        PdfPageSpec(content=show_text("alpha", 72, 700)),
        PdfPageSpec(show_text("beta", 72, 700)),
    ]
    document = _extract(tmp_path, pages)
    assert document.page_count == 2
    assert "alpha" in document.pages[0].text
    assert "beta" in document.pages[1].text


def test_page_without_text_gives_empty_string(tmp_path: Path) -> None:
    assert _extract(tmp_path, [PdfPageSpec()]).pages[0].text == ""


def test_crlf_and_hyphen_marker_are_normalised() -> None:
    assert normalise_page_text("self\x02\r\nheating\r\n") == "self-\nheating\n"


def test_image_of_200_by_100_points_is_kept(tmp_path: Path) -> None:
    page = _extract(tmp_path, [_image_page((100, 500, 200, 100))]).pages[0]
    assert [figure.index for figure in page.figures] == [1]
    assert page.figures[0].bbox == pytest.approx((100, 192, 300, 292), abs=0.5)


def test_image_of_50_by_50_points_is_skipped(tmp_path: Path) -> None:
    page = _extract(tmp_path, [_image_page((100, 500, 50, 50))]).pages[0]
    assert page.figures == ()
    assert page.skipped_images == 1


def test_image_of_400_by_100_points_is_skipped_by_aspect_ratio(tmp_path: Path) -> None:
    page = _extract(tmp_path, [_image_page((100, 500, 400, 100))]).pages[0]
    assert page.figures == ()
    assert page.skipped_images == 1


@pytest.mark.parametrize(
    ("width", "height", "kept"),
    [(72, 72, True), (216, 72, True), (71, 71, False), (217, 72, False)],
)
def test_boundary_sizes_are_inclusive(
    tmp_path: Path, width: float, height: float, kept: bool
) -> None:
    page = _extract(tmp_path, [_image_page((100, 400, width, height))]).pages[0]
    assert (len(page.figures) == 1) is kept


def test_figures_are_numbered_top_to_bottom_then_left_to_right(tmp_path: Path) -> None:
    page = _extract(
        tmp_path, [_image_page((350, 100, 100, 100), (100, 500, 100, 100), (100, 100, 100, 100))]
    ).pages[0]
    by_index = {figure.index: figure.bbox[:2] for figure in page.figures}
    assert by_index[1] == pytest.approx((100, 192), abs=0.5)
    assert by_index[2] == pytest.approx((100, 592), abs=0.5)
    assert by_index[3] == pytest.approx((350, 592), abs=0.5)


def test_skipped_images_keep_their_number(tmp_path: Path) -> None:
    page = _extract(tmp_path, [_image_page((100, 600, 20, 20), (100, 200, 200, 200))]).pages[0]
    assert [figure.index for figure in page.figures] == [2]
    assert page.skipped_images == 1


def test_rendered_png_shows_the_image_colour(tmp_path: Path) -> None:
    figure = _extract(tmp_path, [_image_page((100, 400, 200, 100))]).pages[0].figures[0]
    assert centre_colour(figure.png) == pytest.approx(RED, abs=10)
    with Image.open(io.BytesIO(figure.png)) as image:
        assert image.mode == "RGB"
        assert image.size == (figure.width_px, figure.height_px)


def test_large_image_is_downscaled_to_the_side_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pdfium_extractor, "MAX_FIGURE_SIDE_PX", 100)
    page = _extract(tmp_path, [_image_page((100, 300, 400, 200))]).pages[0]
    assert len(page.figures) == 1
    assert max(page.figures[0].width_px, page.figures[0].height_px) <= 100
    assert page.downscaled_images == 1


def test_text_drawn_over_an_image_appears_in_the_render(tmp_path: Path) -> None:
    content = place_image("Im1", (100, 400, 300, 100)) + show_text("LABEL", 150, 440, size=40)
    page = PdfPageSpec(content=content, images=(("Im1", solid_image(WHITE)),))
    figure = _extract(tmp_path, [page]).pages[0].figures[0]
    with Image.open(io.BytesIO(figure.png)) as image:
        darkest, _ = image.convert("L").getextrema()
    assert isinstance(darkest, int)
    assert darkest < 80


def test_same_image_on_two_pages_gives_one_figure_each(tmp_path: Path) -> None:
    document = _extract(tmp_path, [_image_page((100, 400, 200, 100))] * 2)
    assert [len(page.figures) for page in document.pages] == [1, 1]


def test_extraction_is_deterministic(tmp_path: Path) -> None:
    pages = [_image_page((100, 400, 200, 100))]
    first = _extract(tmp_path, pages)
    second = _extract(tmp_path, pages)
    assert first.pages[0].figures[0].png == second.pages[0].figures[0].png
    assert first.pages[0].text == second.pages[0].text


def test_missing_file_raises_pdf_error(tmp_path: Path) -> None:
    with pytest.raises(PdfError):
        PdfiumExtractor().extract(tmp_path / "absent.pdf")


def test_text_file_raises_pdf_error(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"
    path.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(PdfError):
        PdfiumExtractor().extract(path)


def test_truncated_pdf_raises_pdf_error(tmp_path: Path) -> None:
    data = build_pdf([_image_page((100, 400, 200, 100))])
    path = tmp_path / "cut.pdf"
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(PdfError):
        PdfiumExtractor().extract(path)


def test_pdf_with_zero_pages_raises_pdf_error(tmp_path: Path) -> None:
    with pytest.raises(PdfError):
        _extract(tmp_path, [])


def test_password_protected_pdf_raises_pdf_error(tmp_path: Path) -> None:
    path = tmp_path / "locked.pdf"
    path.write_bytes(build_locked_pdf([PdfPageSpec(content=show_text("secret", 72, 700))]))
    with pytest.raises(PdfError):
        PdfiumExtractor().extract(path)


def test_too_many_pages_raises_pdf_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdfium_extractor, "MAX_PAGES", 1)
    with pytest.raises(PdfError, match="2 pages"):
        _extract(tmp_path, [PdfPageSpec(), PdfPageSpec()])


def test_filtered_images_are_logged_with_counts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    page = PdfPageSpec(
        content=place_image("Im1", (100, 600, 20, 20)) + place_image("Im2", (100, 200, 200, 200)),
        images=(("Im1", solid_image(RED)), ("Im2", solid_image(BLUE))),
    )
    _extract(tmp_path, [page])
    records = [record for record in caplog.records if record.getMessage() == "pdf_figures_filtered"]
    assert len(records) == 1
    assert records[0].__dict__["page"] == 1
    assert records[0].__dict__["skipped_images"] == 1
    assert records[0].__dict__["downscaled_images"] == 0
