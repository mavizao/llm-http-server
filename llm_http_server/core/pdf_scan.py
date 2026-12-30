"""Find the pages of a PDF that only an image can show, in a file that also has pages of text.

Responsibilities:
- Tell a page that draws something, such as a scan, a chart or a diagram, from a blank page and from one with only a little
  text.

@package llm_http_server.core.pdf_scan
@llmdoc Needs `pypdf`. Only pages without useful text get here, so an ordinary text file never pays for it.
"""

from __future__ import annotations

import io
from typing import Any, Sequence

MAX_CONTENT_BYTES = 256 * 1024
"""Most content read in a page, forms included. A page with more than this draws something, and reading it would take long."""
MAX_FORMS = 1000
"""Most forms opened in a page."""

_FILL = {b"f", b"F", b"f*"}
_STROKE = {b"S", b"s"}
_FILL_STROKE = {b"B", b"B*", b"b", b"b*"}
_SHOW_TEXT = {b"Tj", b"TJ", b"'", b'"'}
_COLORS = {b"g": 0, b"rg": 0, b"k": 0, b"sc": 0, b"scn": 0, b"cs": 0, b"G": 1, b"RG": 1, b"K": 1, b"SC": 1, b"SCN": 1, b"CS": 1}
"""Color operators, with the index of the color they set: 0 for filling and 1 for lines."""


def _is_white(operator: bytes, operands: Sequence[Any]) -> bool:
    """Say whether a color operator sets white.

    @param operator Operator of `_COLORS`.
    @param operands Its operands.
    @return True only for a color that is white for sure. The meaning of one component of `sc` depends on the color space.
    """
    try:
        values = [float(value) for value in operands]
    except (TypeError, ValueError):
        return False
    if operator in (b"g", b"G"):
        return values == [1.0]
    if operator in (b"rg", b"RG"):
        return values == [1.0, 1.0, 1.0]
    if operator in (b"k", b"K"):
        return values == [0.0, 0.0, 0.0, 0.0]
    # sc/scn may refer to Lab, ICC or a pattern, not device RGB or CMYK.
    return False


class _Ink:
    """Search for anything a page draws besides text."""

    def __init__(self, reader: Any) -> None:
        """Start without having read anything.

        @param reader `PdfReader` of the file.
        """
        self._reader = reader
        self._bytes = 0
        self._forms: set[tuple[Any, ...]] = set()
        self.text = False

    def draws(self, stream: Any, resources: Any, white: tuple[bool, bool] = (False, False)) -> bool:
        """Follow the operators of a content stream and of the forms it uses, up to the first thing drawn.

        @param stream Content of the page or of a form.
        @param resources Resource dictionary in force, or None.
        @param white Whether the filling and the line colors are white. White paint on paper shows nothing: several
               programs paint a white rectangle on every page.
        @return True for an image, a line, a filled shape or a shading, and also when the content goes above
                MAX_CONTENT_BYTES or MAX_FORMS. `text` tells whether there was any text operator before that.
        @llmdoc A form already read with the same colors and resources is skipped, because it would give the same answer. That
                also ends the loop of a form that draws itself.
        """
        from pypdf.generic import ContentStream

        content = ContentStream(stream, self._reader)
        self._bytes += len(content.get_data())
        if self._bytes > MAX_CONTENT_BYTES:
            return True
        saved: list[tuple[bool, bool]] = []
        objects = (resources or {}).get("/XObject")
        objects = objects.get_object() if objects is not None else {}
        for operands, operator in content.operations:
            if operator == b"q":
                saved.append(white)
            elif operator == b"Q":
                white = saved.pop() if saved else white
            elif operator in _COLORS:
                is_white = _is_white(operator, operands)
                white = (white[0], is_white) if _COLORS[operator] else (is_white, white[1])
            elif operator in _SHOW_TEXT and operands and not self.text:
                # Empty strings, whitespace and TJ spacing numbers do not put text on the page.
                fragmentos = operands[-1] if operator == b"TJ" else (operands[-1],)
                self.text = any(isinstance(fragmento, (str, bytes)) and fragmento.strip() for fragmento in fragmentos)
            elif (operator in _FILL and not white[0] or operator in _STROKE and not white[1]
                  or operator in _FILL_STROKE and not all(white) or operator in (b"sh", b"INLINE IMAGE")):
                return True
            elif operator == b"Do" and operands and operands[0] in objects:
                item = objects[operands[0]].get_object()
                if item.get("/Subtype") == "/Image" or item.get("/Subtype") == "/Form" and self._form_draws(item, resources, white):
                    return True
        return False

    def _form_draws(self, form: Any, resources: Any, white: tuple[bool, bool]) -> bool:
        """Follow the content of a form. Parameters and answer as in `draws`."""
        own = form.get("/Resources")
        resources = own.get_object() if own is not None else resources
        reference = form.indirect_reference
        key = (id(form) if reference is None else reference.idnum, id(resources), white)
        if key in self._forms:
            return False
        self._forms.add(key)
        return len(self._forms) > MAX_FORMS or self.draws(form, resources, white)


def _needs_image(page: Any, reader: Any, has_text: bool) -> bool:
    """Say whether a page without useful text has something its text does not show.

    @param page `PageObject`.
    @param reader `PdfReader` of the file.
    @param has_text True when the page has a little text.
    @return True when the page draws anything besides text, has a visible annotation or has text that cannot be extracted.
    """
    content, resources = page.get_contents(), page.get("/Resources")
    ink = _Ink(reader)
    if content is not None and ink.draws(content, resources.get_object() if resources is not None else None):
        return True
    annotations = page.get("/Annots")
    for reference in annotations.get_object() if annotations is not None else ():
        annotation = reference.get_object()
        # Hidden (bit 2) and NoView (bit 6) appearances are not shown on screen.
        if (annotation.get("/AP") is not None and annotation.get("/Subtype") not in ("/Link", "/Popup")
                and not int(annotation.get("/F", 0)) & 0x22):
            return True
    # Spaces are text too, and a page with nothing else is blank.
    return not has_text and ink.text and not page.extract_text()


def find_scanned_pages(data: bytes, pages: Sequence[str], candidates: Sequence[int]) -> tuple[int, ...]:
    """Pick, among the pages without useful text, the ones that need an image.

    @param data PDF bytes, already read once without error.
    @param pages Text of each page.
    @param candidates Numbers of the pages without useful text, starting at 1.
    @return Numbers of the pages, in order.
    @throws ImportError `pypdf` is not installed.
    @llmdoc A page whose content cannot be read is also picked: losing it in silence is worse than an extra image.
    """
    import pypdf  # optional dependency

    reader = pypdf.PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        reader.decrypt("")
    scanned = []
    for number in candidates:
        try:
            needs_image = _needs_image(reader.pages[number - 1], reader, bool(pages[number - 1]))
        except Exception:
            needs_image = True
        if needs_image:
            scanned.append(number)
    return tuple(scanned)
