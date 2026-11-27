"""PDF parsing into the shared document model (design D9, paper-parsing spec).

Two modes:

* **structured** (``source = "pdf-parser"``): Docling layout analysis, mapped into
  sections and paragraphs by :func:`docling_items_to_document`;
* **plaintext** (``source = "plaintext"``): PyMuPDF text blocks in one unnamed
  section, with no headings detected. This is the "no structure" condition of RQ4.

Both modes check the file first: a file that is not a readable PDF, or a PDF with
no extractable text (OCR is off), raises :class:`ParseError` and never yields a
partial document.

**Adapter rules** (structured mode, from the parser spike, ``docs/parser-spike.md``):

* ``section_header`` items start sections; ``text``, ``paragraph`` and
  ``list_item`` items become paragraphs; ``caption`` items become captions. Page
  headers and footers, footnotes, pictures, tables and formulas are dropped.
* The title is the ``title`` item; else the first ``section_header`` in reading
  order when it is not ``Abstract`` (Docling labels titles as headers); else the
  highest page-1 header above the ``Abstract`` heading, because reading-order
  errors can move the title block to the end of the page. Then come the PDF
  metadata title and, last, the first front-matter line (Docling sometimes labels
  the title as plain text).
* **Front matter** is the part of page 1 above the first heading after the title
  (usually ``Abstract``); without item positions, it is everything before the
  first heading in reading order. Front-matter items are dropped unless they read
  as prose (see :func:`is_prose`): author names, affiliations and e-mail lines go,
  while body paragraphs (an abstract without a heading, or text that reading-order
  errors put early) are kept, in an unnamed section if no heading precedes them.
  On page 1, later short lines that contain an e-mail address or repeat a dropped
  front-matter line are dropped too: in two-column layouts Docling often places a
  second author block inside the introduction.
* Everything from the ``References`` heading onward (appendices included) is
  dropped.

**Plain-text mode** keeps PyMuPDF's text blocks in its reading order, with
line-end hyphenation between lower-case letters removed and whitespace
normalised. It also stops at a block that is a references heading, so all RQ4
conditions cover the same body text and differ only in structure (design D3).
Its title is empty: no structure is inferred.

**Cache.** The parser's output (a list of labelled items for Docling, the text
blocks for PyMuPDF) is cached by the SHA-256 of the file content under
``cache/parsed/<parser>@<version>/``, so the same file is never parsed twice. The
adapter itself is cheap and always runs on the cached items.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, Protocol

from sarag.document import Document

Mode = Literal["structured", "plaintext"]
MODES: tuple[str, ...] = ("structured", "plaintext")
DEFAULT_PARSED_CACHE_DIR = Path("cache/parsed")

REFERENCE_HEADINGS = frozenset({"references", "reference", "bibliography", "literature cited"})
BODY_LABELS = frozenset({"text", "paragraph", "list_item"})
ITEMS_FORMAT = 2
"""Version of the cached item format; part of the cache path."""

PROSE_MIN_WORDS = 20
PROSE_MIN_LOWERCASE_SHARE = 0.5
EMAIL_LINE_MAX_WORDS = 30

_NUMBERING = re.compile(r"^\s*(?:(?:\d+|[IVXLC]+|[A-Z])(?:\.\d+)*)[.)]?\s+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\}\s*@")
_WORD = re.compile(r"\w+")
_LINE_HYPHEN = re.compile(r"([a-z])-\n([a-z])")  # "pro-\nviding" -> "providing"


class ParseError(ValueError):
    """The file could not be turned into a document; the message says why."""


@dataclass(frozen=True, slots=True)
class Item:
    """One parser output element in reading order."""

    label: str
    text: str
    page: int | None = None
    top: float | None = None
    """Distance of the item's top edge from the top of its page, in points."""


# --- text helpers -----------------------------------------------------------------


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def heading_key(text: str) -> str:
    """Heading text without numbering, trailing colon, case and punctuation."""
    text = _NUMBERING.sub("", text.strip()).rstrip(":").strip()
    return " ".join(_WORD.findall(unicodedata.normalize("NFKC", text).lower()))


def is_reference_heading(text: str) -> bool:
    return heading_key(text) in REFERENCE_HEADINGS


def has_email(text: str) -> bool:
    return bool(_EMAIL.search(text))


def is_prose(text: str) -> bool:
    """Reads like body text: long enough, mostly lower-case words, and no e-mail address.

    Author lists and affiliations are short or mostly capitalised ("Department of
    Computer Science"), so they fail this test.
    """
    if has_email(text):
        return False
    words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
    if len(words) < PROSE_MIN_WORDS:
        return False
    lower = sum(1 for w in words if next(ch for ch in w if ch.isalpha()).islower())
    return lower / len(words) >= PROSE_MIN_LOWERCASE_SHARE


# --- structured adapter -------------------------------------------------------------


def _find_title(items: Sequence[Item]) -> int | None:
    """Index of the item that holds the paper title, or ``None``.

    The first ``title`` item; else the first ``section_header`` in reading order,
    if it comes before any ``Abstract`` heading; else (reading-order errors can put
    the title block last) the highest page-1 ``section_header`` above the
    ``Abstract`` heading.
    """
    for i, item in enumerate(items):
        if item.label == "title" and clean_text(item.text):
            return i
    headers = [(i, item) for i, item in enumerate(items)
               if item.label == "section_header" and clean_text(item.text)]
    if not headers:
        return None
    first_i, first = headers[0]
    if heading_key(first.text) != "abstract":
        return None if is_reference_heading(first.text) else first_i
    abstract_top = first.top if first.page == 1 else None
    if abstract_top is None:
        return None
    above = [(item.top, i) for i, item in headers
             if item.page == 1 and item.top is not None and item.top < abstract_top
             and not is_reference_heading(item.text)]
    return min(above)[1] if above else None


def _front_matter_bottom(items: Sequence[Item], title_index: int | None) -> float | None:
    """Top of the highest page-1 heading other than the title (``None`` without positions)."""
    tops = [item.top for i, item in enumerate(items)
            if i != title_index and item.label in ("section_header", "title")
            and item.page == 1 and item.top is not None and clean_text(item.text)]
    return min(tops) if tops else None


def docling_items_to_document(
    items: Sequence[Item], doc_id: str, fallback_title: str = ""
) -> Document:
    """Map Docling items (reading order) to a :class:`Document` with the adapter rules."""
    title_index = _find_title(items)
    title = clean_text(items[title_index].text) if title_index is not None else ""
    zone_bottom = _front_matter_bottom(items, title_index)
    captions: list[str] = []
    # (name, paragraphs); the unnamed preamble holds body text found before the first heading
    sections: list[tuple[str, list[str]]] = [("", [])]
    before_first_heading = True
    front_matter_lines: set[str] = set()
    first_front_matter = ""  # last-resort title: Docling sometimes labels the title as text

    for i, item in enumerate(items):
        text = clean_text(item.text)
        if not text or i == title_index:
            continue
        # Front matter: on page 1 above the first body heading when positions are known,
        # else everything before the first heading in reading order.
        if zone_bottom is not None:
            in_front_matter = item.page == 1 and item.top is not None and item.top < zone_bottom
        else:
            in_front_matter = before_first_heading
        label = "section_header" if item.label == "title" else item.label
        if label == "section_header":
            if is_reference_heading(text):
                break
            if in_front_matter and zone_bottom is not None:
                front_matter_lines.add(text.casefold())  # e.g. a heading-styled author line
                continue
            before_first_heading = False
            sections.append((text, []))
        elif label == "caption":
            captions.append(text)
        elif label in BODY_LABELS:
            if in_front_matter:
                if is_prose(text):
                    sections[-1][1].append(text)
                else:
                    front_matter_lines.add(text.casefold())
                    if not first_front_matter and not has_email(text):
                        first_front_matter = text
                continue
            if item.page == 1 and _is_leaked_front_matter(text, front_matter_lines):
                continue
            sections[-1][1].append(text)

    if not sections[0][1]:
        sections = sections[1:]
    title = title or clean_text(fallback_title) or first_front_matter
    return Document.build(doc_id, title, sections, captions, source="pdf-parser")


def _is_leaked_front_matter(text: str, front_matter_lines: set[str]) -> bool:
    if text.casefold() in front_matter_lines:
        return True
    return has_email(text) and len(text.split()) <= EMAIL_LINE_MAX_WORDS


# --- plain-text adapter -------------------------------------------------------------


def plaintext_blocks_to_document(blocks: Sequence[str], doc_id: str) -> Document:
    """One unnamed section of text blocks, stopping at a references heading block."""
    paragraphs = []
    for block in blocks:
        text = clean_text(block)
        if not text:
            continue
        if is_reference_heading(text):
            break
        paragraphs.append(text)
    return Document.build(doc_id, "", [("", paragraphs)], (), source="plaintext")


# --- parsers ------------------------------------------------------------------------


class ItemParser(Protocol):
    """Turns PDF bytes into labelled items; ``name`` and ``version`` key the cache."""

    name: str
    version: str

    def items(self, data: bytes, filename: str) -> list[Item]: ...


class DoclingParser:
    """Docling with OCR off (born-digital PDFs). Models load once, on first use."""

    name = "docling"

    def __init__(self) -> None:
        self.version = metadata.version("docling")
        self._converter = None

    def _get_converter(self):
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions()
            options.do_ocr = False
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
            )
        return self._converter

    def items(self, data: bytes, filename: str) -> list[Item]:
        from io import BytesIO

        from docling.datamodel.base_models import DocumentStream

        result = self._get_converter().convert(DocumentStream(name=filename, stream=BytesIO(data)))
        doc = result.document
        out = []
        for element, _level in doc.iterate_items():
            label = getattr(element, "label", None)
            label = getattr(label, "value", str(label))
            prov = getattr(element, "prov", None) or []
            page = top = None
            if prov:
                page = prov[0].page_no
                page_size = doc.pages[page].size if page in doc.pages else None
                if page_size is not None:
                    top = round(prov[0].bbox.to_top_left_origin(page_size.height).t, 1)
            out.append(Item(label, getattr(element, "text", "") or "", page, top))
        return out


_default_docling: DoclingParser | None = None


def default_docling_parser() -> DoclingParser:
    """A process-wide Docling parser, so the models are loaded only once."""
    global _default_docling
    if _default_docling is None:
        _default_docling = DoclingParser()
    return _default_docling


def _pymupdf_version() -> str:
    import pymupdf

    return pymupdf.VersionBind


def open_pdf(data: bytes, filename: str = "file"):
    """Open ``data`` with PyMuPDF, or raise :class:`ParseError` if it is not a readable PDF."""
    import pymupdf

    if b"%PDF-" not in data[:1024]:
        raise ParseError(f"{filename} could not be parsed as a PDF (no PDF header)")
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - any PyMuPDF failure means unreadable
        raise ParseError(f"{filename} could not be parsed as a PDF ({exc})") from exc
    if pdf.needs_pass:
        pdf.close()
        raise ParseError(f"{filename} could not be parsed as a PDF (it is password-protected)")
    if pdf.page_count == 0:
        pdf.close()
        raise ParseError(f"{filename} could not be parsed as a PDF (it has no pages)")
    return pdf


def dehyphenate(text: str) -> str:
    """Join words hyphenated across a line break between lower-case letters."""
    return _LINE_HYPHEN.sub(lambda m: m.group(1) + m.group(2), text)


def pdf_text_blocks(data: bytes, filename: str = "file") -> tuple[list[str], str]:
    """PyMuPDF text blocks in reading order, and the PDF's metadata title."""
    pdf = open_pdf(data, filename)
    try:
        blocks = []
        for page in pdf:
            for block in page.get_text("blocks"):
                if block[6] == 0:  # text block (1 = image)
                    blocks.append(dehyphenate(block[4]))
        title = (pdf.metadata or {}).get("title") or ""
    finally:
        pdf.close()
    return blocks, title


# --- entry point --------------------------------------------------------------------


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ParsedCache:
    """Parser output cached as JSON by file content hash."""

    def __init__(self, root: str | Path = DEFAULT_PARSED_CACHE_DIR) -> None:
        self.root = Path(root)
        self.hits = 0
        self.misses = 0

    def path(self, parser: str, version: str, digest: str) -> Path:
        return self.root / f"{parser}@{version}-items{ITEMS_FORMAT}" / f"{digest}.json"

    def load(self, path: Path) -> Any | None:
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        self.hits += 1
        return value

    def save(self, path: Path, value: Any) -> None:
        self.misses += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)


def parse_pdf(
    source: str | Path | bytes,
    *,
    mode: Mode = "structured",
    doc_id: str | None = None,
    filename: str | None = None,
    cache: ParsedCache | None = None,
    parser: ItemParser | None = None,
) -> Document:
    """Parse a PDF (path or bytes) into a :class:`Document`.

    ``doc_id`` defaults to ``pdf-<first 12 hex digits of the content hash>``. Raises
    :class:`ParseError` for an unreadable file or a PDF without extractable text.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown parsing mode {mode!r}; expected one of {MODES}")
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ParseError(f"{filename} could not be read ({exc})") from exc
    else:
        data = bytes(source)
        filename = filename or "uploaded file"
    digest = file_hash(data)
    doc_id = doc_id or f"pdf-{digest[:12]}"
    cache = cache if cache is not None else ParsedCache()

    # Always check readability and extractable text (cheap), even on a cache hit.
    blocks, metadata_title = pdf_text_blocks(data, filename)
    if not any(b.strip() for b in blocks):
        raise ParseError(
            f"No text could be extracted from {filename} (it may be a scanned image; OCR is off)"
        )

    if mode == "plaintext":
        path = cache.path("pymupdf", _pymupdf_version(), digest)
        cached = cache.load(path)
        if cached is None:
            cached = {"blocks": blocks}
            cache.save(path, cached)
        doc = plaintext_blocks_to_document(cached["blocks"], doc_id)
    else:
        parser = parser or default_docling_parser()
        path = cache.path(parser.name, parser.version, digest)
        cached = cache.load(path)
        if cached is None:
            try:
                items = parser.items(data, filename)
            except ParseError:
                raise
            except Exception as exc:  # noqa: BLE001 - report parser failures readably
                raise ParseError(f"{filename} could not be parsed as a PDF ({exc})") from exc
            cached = {"items": [[i.label, i.text, i.page, i.top] for i in items]}
            cache.save(path, cached)
        items = [Item(*fields) for fields in cached["items"]]
        doc = docling_items_to_document(items, doc_id, fallback_title=metadata_title)

    if doc.num_paragraphs == 0:
        raise ParseError(f"No body text could be extracted from {filename}")
    return doc


def parser_info(mode: Mode) -> dict[str, str]:
    """Parser name and version for run configs (design D2: recorded in the config)."""
    if mode == "plaintext":
        return {"parser": "pymupdf", "version": _pymupdf_version()}
    return {"parser": "docling", "version": metadata.version("docling")}
