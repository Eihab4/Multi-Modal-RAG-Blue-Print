"""Shared by every approach: page text and figures from PDFs, with pypdfium2.

This is the only module that imports pypdfium2. PDFium is not thread-safe, so an extractor
must be used from one thread at a time.
"""

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
from PIL import Image

from mmrag.core.errors import PdfError
from mmrag.core.schemas import BoundingBox, ExtractedDocument, ExtractedFigure, ExtractedPage

logger = logging.getLogger(__name__)

RENDER_DPI = 150
MIN_SIDE_PT = 72.0
MAX_ASPECT_RATIO = 3.0
# A longer side above this many pixels is rendered smaller, so one image stays far below the
# request size limit of the providers.
MAX_FIGURE_SIDE_PX = 2000
MAX_PAGES = 2000

_POINTS_PER_INCH = 72.0
_MAX_FORM_DEPTH = 15
# PDFium puts this character where a line ends with a hyphen and the word continues on the
# next line, and drops the line break.
_LINE_END_HYPHEN = "\x02"

type _Point = tuple[float, float]


def normalise_page_text(raw: str) -> str:
    """Use plain line ends and turn PDFium's line-end hyphen marker into a hyphen."""
    return raw.replace("\r\n", "\n").replace(_LINE_END_HYPHEN, "-")


class PdfiumExtractor:
    """Extracts page text and figures with pypdfium2 (implements `PdfExtractor`)."""

    def extract(self, path: Path) -> ExtractedDocument:
        """Return the text and figures of every page of the PDF at `path`.

        Raises `PdfError` when the file is missing, is not a PDF, needs a password, has no
        pages, has more than MAX_PAGES pages or holds a page PDFium cannot read.
        """
        document = _open_document(path)
        pages: list[ExtractedPage] = []
        try:
            page_count = len(document)
            if page_count > MAX_PAGES:
                raise PdfError(f"{path} has {page_count} pages; the limit is {MAX_PAGES}.")
            for number in range(1, page_count + 1):
                pages.append(_extract_page(document, number))
        except pdfium.PdfiumError as error:
            raise PdfError(f"Cannot read page {len(pages) + 1} of {path}: {error}") from error
        finally:
            document.close()
        for page in pages:
            if page.skipped_images or page.downscaled_images:
                logger.info(
                    "pdf_figures_filtered",
                    extra={
                        "page": page.number,
                        "skipped_images": page.skipped_images,
                        "downscaled_images": page.downscaled_images,
                    },
                )
        return ExtractedDocument(page_count=len(pages), pages=tuple(pages))


def _open_document(path: Path) -> pdfium.PdfDocument:
    # pypdfium2 reports a stale error code for a PDF without pages, so the code is not used.
    try:
        return pdfium.PdfDocument(path)
    except (FileNotFoundError, pdfium.PdfiumError) as error:
        raise PdfError(
            f"Cannot open {path} as a PDF: the file is missing, damaged, password-protected "
            "or has no pages."
        ) from error


def _extract_page(document: pdfium.PdfDocument, number: int) -> ExtractedPage:
    page = document[number - 1]
    try:
        text = _extract_text(page)
        frame = _PageFrame.of(page)
        figures: list[ExtractedFigure] = []
        skipped_images = 0
        downscaled_images = 0
        for index, box in enumerate(_locate_images(page, frame), start=1):
            visible_box = frame.clip(box)
            if not _is_figure(visible_box):
                skipped_images += 1
                continue
            figure, downscaled = _render_figure(page, frame, index, visible_box)
            figures.append(figure)
            downscaled_images += int(downscaled)
    finally:
        page.close()
    return ExtractedPage(
        number=number,
        text=text,
        figures=tuple(figures),
        skipped_images=skipped_images,
        downscaled_images=downscaled_images,
    )


def _extract_text(page: pdfium.PdfPage) -> str:
    text_page = page.get_textpage()
    try:
        return normalise_page_text(str(text_page.get_text_bounded()))
    finally:
        text_page.close()


@dataclass(frozen=True)
class _PageFrame:
    """The visible box of a page in PDF coordinates and the page's rotation.

    PDFium reports object positions in PDF coordinates: origin at the bottom-left, y pointing
    up, before the page's /Rotate and not relative to the crop box. A reader, and
    `PdfPage.render`, see display coordinates: origin at the top-left corner of the visible
    box after rotation, y pointing down.
    """

    left: float
    bottom: float
    right: float
    top: float
    rotation: int

    @classmethod
    def of(cls, page: pdfium.PdfPage) -> Self:
        left, bottom, right, top = page.get_bbox()
        return cls(float(left), float(bottom), float(right), float(top), int(page.get_rotation()))

    @property
    def width(self) -> float:
        if self.rotation in (90, 270):
            return self.top - self.bottom
        return self.right - self.left

    @property
    def height(self) -> float:
        if self.rotation in (90, 270):
            return self.right - self.left
        return self.top - self.bottom

    def to_display(self, x: float, y: float) -> _Point:
        if self.rotation == 90:
            return (y - self.bottom, x - self.left)
        if self.rotation == 180:
            return (self.right - x, y - self.bottom)
        if self.rotation == 270:
            return (self.top - y, self.right - x)
        return (x - self.left, self.top - y)

    def clip(self, box: BoundingBox) -> BoundingBox:
        left, top, right, bottom = box
        return (
            min(max(left, 0.0), self.width),
            min(max(top, 0.0), self.height),
            min(max(right, 0.0), self.width),
            min(max(bottom, 0.0), self.height),
        )


def _locate_images(page: pdfium.PdfPage, frame: _PageFrame) -> list[BoundingBox]:
    """Return the display box of every image object, top to bottom then left to right.

    Positions are compared in whole points, so two images whose tops differ by a rounding
    error still count as one row. Images at the same place keep their drawing order.
    """
    image_objects = page.get_objects(
        filter=(pdfium_raw.FPDF_PAGEOBJ_IMAGE,), max_depth=_MAX_FORM_DEPTH
    )
    boxes = [_display_box(image_object, frame) for image_object in image_objects]
    return sorted(boxes, key=lambda box: (round(box[1]), round(box[0])))


def _display_box(image_object: pdfium.PdfObject, frame: _PageFrame) -> BoundingBox:
    corners: list[_Point] = [(float(x), float(y)) for x, y in image_object.get_quad_points()]
    # An image inside a form XObject is positioned in the form's coordinates. The matrix of
    # each enclosing form maps them one level up, ending in page coordinates.
    container = image_object.container
    while container is not None:
        a, b, c, d, e, f = (float(value) for value in container.get_matrix().get())
        corners = [(a * x + c * y + e, b * x + d * y + f) for x, y in corners]
        container = container.container
    display_corners = [frame.to_display(x, y) for x, y in corners]
    xs = [x for x, _ in display_corners]
    ys = [y for _, y in display_corners]
    return (min(xs), min(ys), max(xs), max(ys))


def _is_figure(visible_box: BoundingBox) -> bool:
    left, top, right, bottom = visible_box
    shorter_side, longer_side = sorted((right - left, bottom - top))
    return shorter_side >= MIN_SIDE_PT and longer_side <= MAX_ASPECT_RATIO * shorter_side


def _render_figure(
    page: pdfium.PdfPage, frame: _PageFrame, index: int, visible_box: BoundingBox
) -> tuple[ExtractedFigure, bool]:
    """Render the page region of a figure; the flag says whether it was rendered smaller."""
    left, top, right, bottom = visible_box
    full_scale = RENDER_DPI / _POINTS_PER_INCH
    scale = min(full_scale, MAX_FIGURE_SIDE_PX / max(right - left, bottom - top))
    margins_to_cut = (left, frame.height - bottom, frame.width - right, top)
    bitmap = page.render(scale=scale, crop=margins_to_cut)
    try:
        image: Image.Image = bitmap.to_pil()
        png = io.BytesIO()
        image.convert("RGB").save(png, format="PNG")
    finally:
        bitmap.close()
    figure = ExtractedFigure(
        index=index,
        bbox=visible_box,
        png=png.getvalue(),
        width_px=image.width,
        height_px=image.height,
    )
    return figure, scale < full_scale
