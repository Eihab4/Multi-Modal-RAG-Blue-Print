"""Build small, valid PDF files as bytes, for tests, with the standard library only.

A test describes pages with `PdfPageSpec` and gets the file from `build_pdf`. Page content is
a content-stream string made by joining the fragments returned by `place_image`,
`place_image_with_matrix`, `place_inline_image`, `place_form`, `show_text` and `fill_rectangle`.
All coordinates are PDF user space: points, origin at the bottom-left, y pointing up.
"""

import hashlib
import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

type Color = tuple[int, int, int]
type Box = tuple[float, float, float, float]
type Matrix = tuple[float, float, float, float, float, float]
# left, bottom, width, height in PDF user space
type Rect = tuple[float, float, float, float]

RED: Color = (255, 0, 0)
GREEN: Color = (0, 255, 0)
BLUE: Color = (0, 0, 255)
YELLOW: Color = (255, 255, 0)
WHITE: Color = (255, 255, 255)

LETTER_BOX: Box = (0.0, 0.0, 612.0, 792.0)
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

_FONT_RESOURCE_NAME = "F1"
_QUADRANT_SIDE_PX = 16
_FILE_ID = bytes(range(16))
_PERMISSIONS = -4
_PASSWORD_PADDING = bytes.fromhex(
    "28bf4e5e4e758a4164004e56fffa01082e2e00b6d0683e802f0ca9fe6453697a"
)


@dataclass(frozen=True)
class RasterImage:
    """An 8-bit RGB image: `rgb` holds the rows from top to bottom, three bytes per pixel."""

    width_px: int
    height_px: int
    rgb: bytes


@dataclass(frozen=True)
class FormSpec:
    """A form XObject: its own content stream, bounding box, matrix, images and inner forms."""

    content: str
    bbox: Box
    matrix: Matrix = IDENTITY
    images: tuple[tuple[str, RasterImage], ...] = ()
    forms: tuple[tuple[str, "FormSpec"], ...] = ()


@dataclass(frozen=True)
class PdfPageSpec:
    """One page. `images` and `forms` map the resource names used in `content` to objects."""

    content: str = ""
    images: tuple[tuple[str, RasterImage], ...] = ()
    forms: tuple[tuple[str, FormSpec], ...] = ()
    media_box: Box = LETTER_BOX
    crop_box: Box | None = None
    rotate: int = 0


def solid_image(color: Color, width_px: int = 16, height_px: int = 16) -> RasterImage:
    """Return an image filled with one colour."""
    return RasterImage(width_px, height_px, bytes(color) * (width_px * height_px))


def quadrant_image(
    top_left: Color, top_right: Color, bottom_left: Color, bottom_right: Color
) -> RasterImage:
    """Return a square image whose four quadrants each have one colour."""
    half = _QUADRANT_SIDE_PX
    top_row = bytes(top_left) * half + bytes(top_right) * half
    bottom_row = bytes(bottom_left) * half + bytes(bottom_right) * half
    return RasterImage(2 * half, 2 * half, top_row * half + bottom_row * half)


def place_image(name: str, rect: Rect) -> str:
    """Draw the image resource `name` upright in the given rectangle."""
    left, bottom, width, height = rect
    return place_image_with_matrix(name, (width, 0.0, 0.0, height, left, bottom))


def place_image_with_matrix(name: str, matrix: Matrix) -> str:
    """Draw the image resource `name`; `matrix` maps the unit square onto the page."""
    return f"q {_numbers(matrix)} cm /{name} Do Q\n"


def place_inline_image(image: RasterImage, matrix: Matrix) -> str:
    """Draw `image` as an inline image (BI ... ID ... EI), hex encoded."""
    return (
        f"q {_numbers(matrix)} cm\n"
        f"BI /W {image.width_px} /H {image.height_px} /CS /RGB /BPC 8 /F /AHx ID\n"
        f"{image.rgb.hex()}>\nEI Q\n"
    )


def place_form(name: str, matrix: Matrix = IDENTITY) -> str:
    """Draw the form resource `name` with `matrix` as the current transformation."""
    return f"q {_numbers(matrix)} cm /{name} Do Q\n"


def show_text(text: str, left: float, baseline: float, size: float = 12.0) -> str:
    """Draw one line of black Helvetica text. `text` must be ASCII."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return (
        f"BT 0 0 0 rg /{_FONT_RESOURCE_NAME} {_numbers((size,))} Tf "
        f"{_numbers((left, baseline))} Td ({escaped}) Tj ET\n"
    )


def fill_rectangle(color: Color, rect: Rect) -> str:
    """Fill a rectangle with one colour (a vector drawing, not an image object)."""
    red, green, blue = (component / 255 for component in color)
    return f"q {_numbers((red, green, blue))} rg {_numbers(rect)} re f Q\n"


def build_pdf(pages: Sequence[PdfPageSpec], *, user_password: str | None = None) -> bytes:
    """Return a PDF file with the given pages.

    An empty `pages` gives a file whose page tree has no pages. With `user_password` the file
    is encrypted with the standard security handler (40-bit RC4), so a reader needs that
    password to open it; an empty string encrypts the file but lets any reader open it.
    """
    writer = _ObjectWriter()
    catalog_number = writer.reserve()
    page_tree_number = writer.reserve()
    font_number = writer.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_numbers = [_add_page(writer, page, page_tree_number, font_number) for page in pages]
    kids = " ".join(f"{number} 0 R" for number in page_numbers)
    writer.fill(catalog_number, f"<< /Type /Catalog /Pages {page_tree_number} 0 R >>")
    writer.fill(page_tree_number, f"<< /Type /Pages /Kids [{kids}] /Count {len(page_numbers)} >>")
    return writer.serialize(catalog_number, user_password)


def build_locked_pdf(pages: Sequence[PdfPageSpec]) -> bytes:
    """Return an encrypted PDF that a reader cannot open without a password."""
    return build_pdf(pages, user_password="open sesame")  # noqa: S106 (locks a test file only)


class _ObjectWriter:
    """Collects numbered PDF objects and writes the file with its cross-reference table."""

    def __init__(self) -> None:
        self._dictionaries: list[str] = []
        self._streams: list[bytes | None] = []
        self._numbers_by_image: dict[RasterImage, int] = {}

    def reserve(self) -> int:
        return self.add("")

    def add(self, dictionary: str, stream: bytes | None = None) -> int:
        self._dictionaries.append(dictionary)
        self._streams.append(stream)
        return len(self._dictionaries)

    def fill(self, number: int, dictionary: str) -> None:
        self._dictionaries[number - 1] = dictionary

    def add_image(self, image: RasterImage) -> int:
        """Add `image` once; equal images share one object, as real PDF writers do."""
        known_number = self._numbers_by_image.get(image)
        if known_number is not None:
            return known_number
        dictionary = (
            f"<< /Type /XObject /Subtype /Image /Width {image.width_px} "
            f"/Height {image.height_px} /ColorSpace /DeviceRGB /BitsPerComponent 8"
        )
        number = self.add(dictionary, image.rgb)
        self._numbers_by_image[image] = number
        return number

    def serialize(self, catalog_number: int, user_password: str | None) -> bytes:
        encryption = None if user_password is None else _Encryption(user_password)
        output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = []
        for number, (dictionary, stream) in enumerate(
            zip(self._dictionaries, self._streams, strict=True), start=1
        ):
            offsets.append(len(output))
            output += f"{number} 0 obj\n".encode("ascii")
            if stream is None:
                output += dictionary.encode("ascii") + b"\n"
            else:
                data = stream if encryption is None else encryption.encrypt(number, stream)
                output += f"{dictionary} /Length {len(data)} >>\nstream\n".encode("ascii")
                output += data + b"\nendstream\n"
            output += b"endobj\n"
        trailer = f"/Size {len(offsets) + 1} /Root {catalog_number} 0 R"
        if encryption is not None:
            offsets.append(len(output))
            encrypt_number = len(offsets)
            output += f"{encrypt_number} 0 obj\n{encryption.dictionary()}\nendobj\n".encode("ascii")
            file_id = _FILE_ID.hex()
            trailer = (
                f"/Size {len(offsets) + 1} /Root {catalog_number} 0 R "
                f"/Encrypt {encrypt_number} 0 R /ID [<{file_id}> <{file_id}>]"
            )
        xref_offset = len(output)
        output += f"xref\n0 {len(offsets) + 1}\n0000000000 65535 f \n".encode("ascii")
        for offset in offsets:
            output += f"{offset:010d} 00000 n \n".encode("ascii")
        output += f"trailer\n<< {trailer} >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
        return bytes(output)


def _add_page(
    writer: _ObjectWriter, page: PdfPageSpec, page_tree_number: int, font_number: int
) -> int:
    xobjects = [(name, writer.add_image(image)) for name, image in page.images]
    xobjects += [(name, _add_form(writer, form)) for name, form in page.forms]
    content_number = writer.add("<<", page.content.encode("latin-1"))
    crop_box = "" if page.crop_box is None else f" /CropBox [{_numbers(page.crop_box)}]"
    rotate = "" if page.rotate == 0 else f" /Rotate {page.rotate}"
    return writer.add(
        f"<< /Type /Page /Parent {page_tree_number} 0 R /MediaBox [{_numbers(page.media_box)}]"
        f"{crop_box}{rotate} /Contents {content_number} 0 R /Resources << "
        f"/Font << /{_FONT_RESOURCE_NAME} {font_number} 0 R >> "
        f"/XObject << {_references(xobjects)} >> >> >>"
    )


def _add_form(writer: _ObjectWriter, form: FormSpec) -> int:
    xobjects = [(name, writer.add_image(image)) for name, image in form.images]
    xobjects += [(name, _add_form(writer, inner_form)) for name, inner_form in form.forms]
    dictionary = (
        f"<< /Type /XObject /Subtype /Form /BBox [{_numbers(form.bbox)}] "
        f"/Matrix [{_numbers(form.matrix)}] "
        f"/Resources << /XObject << {_references(xobjects)} >> >>"
    )
    return writer.add(dictionary, form.content.encode("latin-1"))


def _references(named_numbers: Sequence[tuple[str, int]]) -> str:
    return " ".join(f"/{name} {number} 0 R" for name, number in named_numbers)


def _numbers(values: Sequence[float]) -> str:
    return " ".join(f"{value:.6f}".rstrip("0").rstrip(".") for value in values)


class _Encryption:
    """Standard security handler, revision 2 (PDF 1.7, section 7.6.3), owner = user password."""

    def __init__(self, user_password: str) -> None:
        padded_password = (user_password.encode("latin-1") + _PASSWORD_PADDING)[:32]
        owner_key = _md5(padded_password)[:5]
        self._owner_entry = _rc4(owner_key, padded_password)
        permissions = _PERMISSIONS.to_bytes(4, "little", signed=True)
        self._file_key = _md5(padded_password + self._owner_entry + permissions + _FILE_ID)[:5]
        self._user_entry = _rc4(self._file_key, _PASSWORD_PADDING)

    def dictionary(self) -> str:
        return (
            f"<< /Filter /Standard /V 1 /R 2 /Length 40 /P {_PERMISSIONS} "
            f"/O <{self._owner_entry.hex()}> /U <{self._user_entry.hex()}> >>"
        )

    def encrypt(self, object_number: int, data: bytes) -> bytes:
        object_key = _md5(self._file_key + object_number.to_bytes(3, "little") + b"\x00\x00")[:10]
        return _rc4(object_key, data)


def _md5(data: bytes) -> bytes:
    return hashlib.md5(data, usedforsecurity=False).digest()


def _rc4(key: bytes, data: bytes) -> bytes:
    state = list(range(256))
    swap_index = 0
    for index in range(256):
        swap_index = (swap_index + state[index] + key[index % len(key)]) % 256
        state[index], state[swap_index] = state[swap_index], state[index]
    output = bytearray()
    first = second = 0
    for byte in data:
        first = (first + 1) % 256
        second = (second + state[first]) % 256
        state[first], state[second] = state[second], state[first]
        output.append(byte ^ state[(state[first] + state[second]) % 256])
    return bytes(output)


def write_pdf(path: Path, pages: Sequence[PdfPageSpec]) -> Path:
    """Write a PDF with the given pages to `path` and return the path."""
    path.write_bytes(build_pdf(pages))
    return path


def text_and_image_page(text: str, color: Color = RED) -> PdfPageSpec:
    """A page with one line of text near the top and one 200 x 150 pt image below it."""
    return PdfPageSpec(
        content=show_text(text, 72, 720) + place_image("Im1", (100, 300, 200, 150)),
        images=(("Im1", solid_image(color)),),
    )


def centre_colour(png: bytes) -> Color:
    """The RGB colour of the centre pixel of a PNG."""
    with Image.open(io.BytesIO(png)) as image:
        rgb = image.convert("RGB")
        pixel = rgb.getpixel((rgb.width // 2, rgb.height // 2))
    if not isinstance(pixel, tuple):
        raise TypeError(f"expected an RGB pixel, got {pixel!r}")
    return (int(pixel[0]), int(pixel[1]), int(pixel[2]))
