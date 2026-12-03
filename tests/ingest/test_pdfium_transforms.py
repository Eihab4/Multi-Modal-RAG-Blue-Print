import math
from pathlib import Path

import pytest
from pdf_builder import (
    GREEN,
    RED,
    FormSpec,
    PdfPageSpec,
    centre_colour,
    place_form,
    place_image,
    place_image_with_matrix,
    place_inline_image,
    solid_image,
    write_pdf,
)

from mmrag.core.schemas import ExtractedFigure, ExtractedPage
from mmrag.ingest.pdfium_extractor import PdfiumExtractor

IMAGE = (("Im1", solid_image(RED)),)


def _page(tmp_path: Path, spec: PdfPageSpec) -> ExtractedPage:
    return PdfiumExtractor().extract(write_pdf(tmp_path / "doc.pdf", [spec])).pages[0]


def _only_figure(tmp_path: Path, spec: PdfPageSpec) -> ExtractedFigure:
    figures = _page(tmp_path, spec).figures
    assert len(figures) == 1
    return figures[0]


@pytest.mark.parametrize(
    ("rotate", "expected"),
    [(90, (500, 100, 600, 300)), (180, (312, 500, 512, 600)), (270, (192, 312, 292, 512))],
)
def test_rotated_page(tmp_path: Path, rotate: int, expected: tuple[float, ...]) -> None:
    spec = PdfPageSpec(
        content=place_image("Im1", (100, 500, 200, 100)), images=IMAGE, rotate=rotate
    )
    figure = _only_figure(tmp_path, spec)
    assert figure.bbox == pytest.approx(expected, abs=1)
    assert centre_colour(figure.png) == pytest.approx(RED, abs=10)


def test_crop_box_not_starting_at_origin(tmp_path: Path) -> None:
    spec = PdfPageSpec(
        content=place_image("Im1", (150, 200, 200, 100)),
        images=IMAGE,
        crop_box=(100, 100, 500, 700),
    )
    figure = _only_figure(tmp_path, spec)
    assert figure.bbox == pytest.approx((50, 400, 250, 500), abs=1)
    assert centre_colour(figure.png) == pytest.approx(RED, abs=10)


def test_image_rotated_by_its_matrix(tmp_path: Path) -> None:
    side, angle = 150.0, math.radians(30)
    matrix = (
        side * math.cos(angle),
        side * math.sin(angle),
        -side * math.sin(angle),
        side * math.cos(angle),
        200.0,
        300.0,
    )
    figure = _only_figure(
        tmp_path, PdfPageSpec(content=place_image_with_matrix("Im1", matrix), images=IMAGE)
    )
    top = 792 - (300 + side * math.sin(angle) + side * math.cos(angle))
    expected = (200 - side * math.sin(angle), top, 200 + side * math.cos(angle), 492)
    assert figure.bbox == pytest.approx(expected, abs=1)
    assert centre_colour(figure.png) == pytest.approx(RED, abs=10)


def test_image_partly_outside_the_page_is_clipped(tmp_path: Path) -> None:
    spec = PdfPageSpec(content=place_image("Im1", (-100, 400, 300, 100)), images=IMAGE)
    figure = _only_figure(tmp_path, spec)
    assert figure.bbox == pytest.approx((0, 292, 200, 392), abs=1)
    assert centre_colour(figure.png) == pytest.approx(RED, abs=10)


def test_image_inside_a_form_is_placed_by_the_form_matrix(tmp_path: Path) -> None:
    form = FormSpec(
        content=place_image("Im1", (0, 0, 100, 100)),
        bbox=(0, 0, 100, 100),
        matrix=(1, 0, 0, 1, 300, 400),
        images=IMAGE,
    )
    spec = PdfPageSpec(content=place_form("Fm1"), forms=(("Fm1", form),))
    figure = _only_figure(tmp_path, spec)
    assert figure.bbox == pytest.approx((300, 292, 400, 392), abs=1)
    assert centre_colour(figure.png) == pytest.approx(RED, abs=10)


def test_image_inside_a_scaled_form_inside_a_form(tmp_path: Path) -> None:
    inner = FormSpec(
        content=place_image("Im1", (0, 0, 50, 50)),
        bbox=(0, 0, 50, 50),
        matrix=(1, 0, 0, 1, 50, 50),
        images=IMAGE,
    )
    outer = FormSpec(
        content=place_form("Fm2"),
        bbox=(0, 0, 200, 200),
        matrix=(2, 0, 0, 2, 0, 0),
        forms=(("Fm2", inner),),
    )
    spec = PdfPageSpec(content=place_form("Fm1"), forms=(("Fm1", outer),))
    figure = _only_figure(tmp_path, spec)
    assert figure.bbox == pytest.approx((100, 592, 200, 692), abs=1)
    assert centre_colour(figure.png) == pytest.approx(RED, abs=10)


def test_inline_image_is_found_and_numbered(tmp_path: Path) -> None:
    spec = PdfPageSpec(content=place_inline_image(solid_image(GREEN), (100, 0, 0, 100, 200, 300)))
    figure = _only_figure(tmp_path, spec)
    assert figure.index == 1
    assert figure.bbox == pytest.approx((200, 392, 300, 492), abs=1)
    assert centre_colour(figure.png) == pytest.approx(GREEN, abs=10)


def test_direct_and_nested_images_share_one_numbering(tmp_path: Path) -> None:
    form = FormSpec(
        content=place_image("Im1", (0, 0, 100, 100)),
        bbox=(0, 0, 100, 100),
        matrix=(1, 0, 0, 1, 100, 600),
        images=IMAGE,
    )
    spec = PdfPageSpec(
        content=place_image("Im2", (100, 200, 100, 100)) + place_form("Fm1"),
        images=(("Im2", solid_image(GREEN)),),
        forms=(("Fm1", form),),
    )
    figures = _page(tmp_path, spec).figures
    assert [figure.index for figure in figures] == [1, 2]
    assert centre_colour(figures[0].png) == pytest.approx(RED, abs=10)
    assert centre_colour(figures[1].png) == pytest.approx(GREEN, abs=10)
