"""Shared structured document model (design D2, paper-parsing spec).

Every paper, whether it comes from a QASPER record or a parsed PDF, is turned
into a :class:`Document`: an ordered list of sections, each holding an ordered
list of paragraphs. Indices are positions, so ``doc.sections[i].index == i`` and
``doc.sections[i].paragraphs[j]`` has ``section_index == i`` and ``index == j``.
Chunk provenance (group 3) refers to paragraphs by these two indices.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

Source = Literal["qasper", "pdf-parser", "plaintext"]
SOURCES: tuple[str, ...] = ("qasper", "pdf-parser", "plaintext")
ABSTRACT_SECTION_NAME = "Abstract"


@dataclass(frozen=True, slots=True)
class Paragraph:
    section_index: int
    index: int
    text: str


@dataclass(frozen=True, slots=True)
class Section:
    index: int
    name: str
    paragraphs: tuple[Paragraph, ...]

    def __post_init__(self) -> None:
        for position, paragraph in enumerate(self.paragraphs):
            if paragraph.section_index != self.index or paragraph.index != position:
                raise ValueError(
                    f"Paragraph at position {position} of section {self.index} has indices "
                    f"({paragraph.section_index}, {paragraph.index})"
                )


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    title: str
    sections: tuple[Section, ...]
    captions: tuple[str, ...]
    source: Source

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"Unknown document source {self.source!r}; expected one of {SOURCES}")
        for position, section in enumerate(self.sections):
            if section.index != position:
                raise ValueError(f"Section at position {position} has index {section.index}")

    @classmethod
    def build(
        cls,
        id: str,
        title: str,
        sections: Iterable[tuple[str, Sequence[str]]],
        captions: Iterable[str] = (),
        source: Source = "qasper",
    ) -> Document:
        """Build a document from ``(section_name, [paragraph_text, ...])`` pairs in order.

        Indices are assigned from positions. Texts are kept as given; callers decide
        what to drop (for example, empty paragraphs) before building.
        """
        built = []
        for s_idx, (name, texts) in enumerate(sections):
            paragraphs = tuple(Paragraph(s_idx, p_idx, text) for p_idx, text in enumerate(texts))
            built.append(Section(s_idx, name, paragraphs))
        return cls(id=id, title=title, sections=tuple(built), captions=tuple(captions), source=source)

    def paragraphs(self) -> Iterator[Paragraph]:
        """All paragraphs in reading order."""
        for section in self.sections:
            yield from section.paragraphs

    def paragraph(self, section_index: int, paragraph_index: int) -> Paragraph:
        return self.sections[section_index].paragraphs[paragraph_index]

    @property
    def num_paragraphs(self) -> int:
        return sum(len(section.paragraphs) for section in self.sections)
