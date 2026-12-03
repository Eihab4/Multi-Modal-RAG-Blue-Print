import io

import pytest
from paths import SAMPLE_PDF
from PIL import Image

from mmrag.core.schemas import ExtractedDocument
from mmrag.ingest.pdfium_extractor import RENDER_DPI, PdfiumExtractor

TEN_FIGURES = {(1, 2), (3, 1), (4, 1), (5, 1), (7, 1), (7, 2), (10, 1), (14, 1), (16, 1), (21, 1)}


@pytest.fixture(scope="module")
def sample() -> ExtractedDocument:
    return PdfiumExtractor().extract(SAMPLE_PDF)


def test_sample_has_40_pages(sample: ExtractedDocument) -> None:
    assert sample.page_count == 40


def test_sample_keeps_exactly_the_ten_figures(sample: ExtractedDocument) -> None:
    found = {(page.number, figure.index) for page in sample.pages for figure in page.figures}
    assert found == TEN_FIGURES
    assert sample.pages[0].skipped_images == 1
    assert all(page.skipped_images == 0 for page in sample.pages[1:])
    assert all(page.downscaled_images == 0 for page in sample.pages)


def test_sample_text_contains_known_facts(sample: ExtractedDocument) -> None:
    def page_text(number: int) -> str:
        return " ".join(sample.pages[number - 1].text.split())

    assert "3,300 cubic feet per minute" in page_text(6)
    assert "Open cup flash point 360°F 275°F" in page_text(8)
    assert "approximately 322 pounds of dust fines" in page_text(23)


def test_sample_text_has_no_control_characters(sample: ExtractedDocument) -> None:
    for page in sample.pages:
        assert "\x02" not in page.text
        assert "\r" not in page.text


def test_sample_figures_are_rgb_pngs(sample: ExtractedDocument) -> None:
    for page in sample.pages:
        for figure in page.figures:
            left, top, right, bottom = figure.bbox
            with Image.open(io.BytesIO(figure.png)) as image:
                assert image.mode == "RGB"
                assert image.size == (figure.width_px, figure.height_px)
            assert figure.width_px == pytest.approx((right - left) * RENDER_DPI / 72, abs=2)
            assert figure.height_px == pytest.approx((bottom - top) * RENDER_DPI / 72, abs=2)
