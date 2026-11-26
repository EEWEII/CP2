import dataclasses

import pytest

from sarag.document import Document, Paragraph, Section


def three_by_two() -> Document:
    return Document.build(
        id="doc-1",
        title="A Paper",
        sections=[
            ("Introduction", ["intro 0", "intro 1"]),
            ("Method", ["method 0", "method 1"]),
            ("Results", ["results 0", "results 1"]),
        ],
        captions=["Figure 1: An overview."],
    )


def test_sections_and_paragraphs_keep_order_and_indices():
    doc = three_by_two()
    assert [s.name for s in doc.sections] == ["Introduction", "Method", "Results"]
    for s_idx, section in enumerate(doc.sections):
        assert section.index == s_idx
        assert len(section.paragraphs) == 2
        for p_idx, paragraph in enumerate(section.paragraphs):
            assert (paragraph.section_index, paragraph.index) == (s_idx, p_idx)
    assert doc.paragraph(1, 0).text == "method 0"
    assert doc.paragraph(2, 1).text == "results 1"


def test_reading_order_iteration_and_counts():
    doc = three_by_two()
    assert [p.text for p in doc.paragraphs()] == [
        "intro 0", "intro 1", "method 0", "method 1", "results 0", "results 1",
    ]
    assert doc.num_paragraphs == 6
    assert doc.captions == ("Figure 1: An overview.",)
    assert doc.source == "qasper"


def test_empty_section_is_allowed():
    doc = Document.build("d", "t", [("Method", []), ("Method ::: Encoder", ["text"])])
    assert doc.sections[0].paragraphs == ()
    assert doc.paragraph(1, 0) == Paragraph(1, 0, "text")


def test_document_is_immutable():
    doc = three_by_two()
    with pytest.raises(dataclasses.FrozenInstanceError):
        doc.title = "changed"  # type: ignore[misc]


def test_inconsistent_indices_are_rejected():
    with pytest.raises(ValueError):
        Section(0, "S", (Paragraph(0, 1, "wrong position"),))
    with pytest.raises(ValueError):
        Section(0, "S", (Paragraph(3, 0, "wrong section"),))
    with pytest.raises(ValueError):
        Document("d", "t", (Section(1, "S", ()),), (), "qasper")


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="source"):
        Document.build("d", "t", [], source="grobid")  # type: ignore[arg-type]
