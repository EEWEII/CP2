"""Small generated research-paper PDFs for the parsing tests.

The PDFs are drawn with PyMuPDF, so the tests need no third-party paper files:
a title, author / affiliation / e-mail lines, an ``Abstract`` heading, numbered
sections with body paragraphs, a ``References`` section, and an appendix after it.
"""

from __future__ import annotations

import pymupdf

TITLE = "Structure Matters for Retrieval over Scientific Papers"
AUTHORS = "Alice Example and Bob Sample"
AFFILIATION = "Department of Computer Science, Example University"
EMAIL = "{alice,bob}@example.edu"

ABSTRACT = (
    "We study how the structure of a scientific paper can be used when it is split into "
    "passages for retrieval. Our experiments show that keeping sections intact helps the "
    "retriever find the evidence that answers a question about the paper."
)
SECTIONS = [
    ("1 Introduction", [
        "Question answering over research papers needs the passages that contain the answer. "
        "A retriever ranks passages of one paper, and a language model writes the answer from "
        "the passages that fit into a fixed budget of tokens.",
        "In this paper we compare chunking methods that ignore the structure of the paper with "
        "methods that follow its sections and paragraphs, and we measure how often the gold "
        "evidence is retrieved.",
    ]),
    ("2 Method", [
        "Each paper is parsed into sections and paragraphs. The section chunker merges the "
        "paragraphs of one section until a target length is reached, and it never crosses the "
        "boundary between two sections.",
        "The heading variant adds the title of the paper and the name of the section in front "
        "of every chunk, so the embedding model can see where the passage comes from.",
    ]),
    ("3 Results", [
        "The section chunker with headings retrieves more of the gold evidence than fixed "
        "windows at every budget, and the difference is largest for the smallest budget that "
        "we tested in our experiments.",
    ]),
]
REFERENCES = [
    "Alice Example. 2020. A study of passages. In Proceedings of a Workshop, pages 1-10.",
    "Bob Sample. 2021. Another study of chunks. Journal of Examples, 3(2):11-20.",
]
APPENDIX = ("A Appendix", "This appendix text comes after the references and must be dropped.")


class _Writer:
    def __init__(self, columns: int) -> None:
        self.pdf = pymupdf.open()
        self.columns = columns
        self.width, self.height, self.margin, self.gap = 612, 792, 54, 18
        self.column_width = (self.width - 2 * self.margin - (columns - 1) * self.gap) / columns
        self._new_page()

    def _new_page(self) -> None:
        self.page = self.pdf.new_page(width=self.width, height=self.height)
        self.column = 0
        self.y = self.margin

    def _advance_column(self) -> None:
        self.column += 1
        if self.column >= self.columns:
            self._new_page()
        else:
            self.y = self.top

    def full_width(self, text: str, size: float, bold: bool = False, gap: float = 6) -> None:
        rect = pymupdf.Rect(self.margin, self.y, self.width - self.margin, self.y + size * 4)
        font = "hebo" if bold else "helv"
        self.page.insert_textbox(rect, text, fontsize=size, fontname=font, align=1)
        self.y += size * 1.4 * (1 + len(text) // 90) + gap
        self.top = self.y

    def block(self, text: str, size: float = 10, bold: bool = False, gap: float = 8) -> None:
        font = "hebo" if bold else "helv"
        chars_per_line = int(self.column_width / (size * 0.5))
        lines = max(1, -(-len(text) // chars_per_line))
        height = lines * size * 1.45 + size
        if self.y + height > self.height - self.margin:
            self._advance_column()
        x0 = self.margin + self.column * (self.column_width + self.gap)
        rect = pymupdf.Rect(x0, self.y, x0 + self.column_width, self.y + height + size * 2)
        self.page.insert_textbox(rect, text, fontsize=size, fontname=font)
        self.y += height + gap


def sample_paper_pdf(columns: int = 1) -> bytes:
    """A generated paper PDF with ``columns`` text columns."""
    w = _Writer(columns)
    w.top = w.y
    w.full_width(TITLE, 16, bold=True, gap=10)
    w.full_width(AUTHORS, 11, gap=2)
    w.full_width(AFFILIATION, 10, gap=2)
    w.full_width(EMAIL, 10, gap=18)
    w.block("Abstract", 12, bold=True, gap=4)
    w.block(ABSTRACT)
    for heading, paragraphs in SECTIONS:
        w.block(heading, 12, bold=True, gap=4)
        for paragraph in paragraphs:
            w.block(paragraph)
    w.block("References", 12, bold=True, gap=4)
    for reference in REFERENCES:
        w.block(reference, 9)
    w.block(APPENDIX[0], 12, bold=True, gap=4)
    w.block(APPENDIX[1])
    data = w.pdf.tobytes()
    w.pdf.close()
    return data


def blank_pdf() -> bytes:
    """A one-page PDF with a drawn shape and no text (like a scan without OCR)."""
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.draw_rect(pymupdf.Rect(100, 100, 300, 300), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    data = pdf.tobytes()
    pdf.close()
    return data
