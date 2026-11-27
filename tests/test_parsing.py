"""PDF parsing adapter (task 9.1, paper-parsing spec, design D9).

Fast tests run the adapter rules on hand-made Docling items, the file checks on
generated PDFs, and the cache with a fake parser. Tests marked ``pdf`` run Docling
itself (model load, a few seconds per file): ``pytest -m pdf``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pdf_samples import (
    ABSTRACT,
    AFFILIATION,
    APPENDIX,
    AUTHORS,
    EMAIL,
    REFERENCES,
    SECTIONS,
    TITLE,
    blank_pdf,
    sample_paper_pdf,
)
from sarag.parsing import (
    Item,
    ParseError,
    ParsedCache,
    docling_items_to_document,
    heading_key,
    is_prose,
    parse_pdf,
    plaintext_blocks_to_document,
)

PROSE = (
    "We propose a simple method that keeps the structure of the paper when it is split into "
    "passages, and we show that it retrieves more of the evidence than fixed windows do."
)
LONG_AUTHOR_LIST = (
    "Alice Example 1 , Bob Sample 2 , Carol Test 1 , Dan Demo 3 , Eve Mock 2 , Frank Stub 1 , "
    "Grace Fake 3 , Heidi Proto 2 , Ivan Dummy 1 , Judy Model 3 , Mallory Case 2"
)


def items(*rows) -> list[Item]:
    return [Item(*row) for row in rows]


def all_texts(doc) -> list[str]:
    return [p.text for p in doc.paragraphs()]


# --- text helpers --------------------------------------------------------------------


def test_heading_key_ignores_numbering_case_and_colon():
    assert heading_key("7 References") == "references"
    assert heading_key("REFERENCES:") == "references"
    assert heading_key("2.3.1 Neutral Features") == "neutral features"


@pytest.mark.parametrize(
    "text, expected",
    [
        (PROSE, True),
        ("Alice Example and Bob Sample", False),
        ("Department of Computer Science and Engineering, The Chinese University of Hong Kong", False),
        (LONG_AUTHOR_LIST, False),
        (PROSE + " Contact: alice@example.edu", False),
        ("1{lijj, yfgao}@cse.cuhk.edu.hk " + PROSE, False),
    ],
)
def test_is_prose(text, expected):
    assert is_prose(text) is expected


# --- structured adapter (Docling items) -------------------------------------------------


def test_title_from_header_and_front_matter_dropped():
    doc = docling_items_to_document(items(
        ("section_header", TITLE, 1),
        ("text", AUTHORS, 1),
        ("text", AFFILIATION, 1),
        ("text", EMAIL, 1),
        ("section_header", "Abstract", 1),
        ("text", ABSTRACT, 1),
        ("section_header", "1 Introduction", 1),
        ("text", PROSE, 1),
    ), "p1")
    assert doc.title == TITLE
    assert doc.source == "pdf-parser"
    assert [s.name for s in doc.sections] == ["Abstract", "1 Introduction"]
    assert all_texts(doc) == [ABSTRACT, PROSE]


def test_title_item_is_used_when_present():
    doc = docling_items_to_document(items(
        ("page_header", "arXiv:2001.00001v1 [cs.CL] 1 Jan 2020", 1),
        ("title", TITLE, 1),
        ("text", AUTHORS, 1),
        ("section_header", "Abstract", 1),
        ("text", ABSTRACT, 1),
    ), "p1")
    assert doc.title == TITLE
    assert all_texts(doc) == [ABSTRACT]


def test_prose_before_abstract_is_kept():
    # Reading-order errors can put body paragraphs before the Abstract heading.
    doc = docling_items_to_document(items(
        ("section_header", TITLE, 1),
        ("text", AUTHORS, 1),
        ("text", PROSE, 1),
        ("section_header", "Abstract", 1),
        ("text", ABSTRACT, 1),
    ), "p1")
    assert doc.sections[0].name == ""
    assert all_texts(doc) == [PROSE, ABSTRACT]


def test_title_placed_last_by_reading_order_found_by_position():
    # Docling put the title block after the body; positions still identify it.
    doc = docling_items_to_document(items(
        ("section_header", "Abstract", 1, 160.0),
        ("text", ABSTRACT, 1, 180.0),
        ("section_header", "1 Introduction", 1, 260.0),
        ("text", PROSE, 1, 280.0),
        ("section_header", TITLE, 1, 60.0),
        ("text", f"{AUTHORS} {AFFILIATION} {EMAIL}", 1, 90.0),
    ), "p1")
    assert doc.title == TITLE
    assert [s.name for s in doc.sections] == ["Abstract", "1 Introduction"]
    assert all_texts(doc) == [ABSTRACT, PROSE]


def test_body_text_below_front_matter_zone_kept_even_if_early_in_reading_order():
    figure_text = "Reference Question: What is the daily mean temperature?"
    doc = docling_items_to_document(items(
        ("section_header", TITLE, 1, 60.0),
        ("text", AUTHORS, 1, 90.0),
        ("text", figure_text, 1, 200.0),  # right column, below the Abstract heading
        ("section_header", "Abstract", 1, 160.0),
        ("text", ABSTRACT, 1, 180.0),
    ), "p1")
    assert all_texts(doc) == [figure_text, ABSTRACT]


def test_leaked_author_block_on_page_one_is_dropped():
    # A second author block that Docling placed inside the introduction.
    second_affiliation = "Tsinghua University Haidian District, Beijing, China"
    doc = docling_items_to_document(items(
        ("section_header", TITLE, 1),
        ("text", "Biao Liu", 1),
        ("text", second_affiliation, 1),
        ("text", "liubiao@example.com", 1),
        ("section_header", "Abstract", 1),
        ("text", ABSTRACT, 1),
        ("section_header", "1 Introduction", 1),
        ("text", PROSE, 1),
        ("text", second_affiliation, 1),
        ("text", "aihuang@example.edu", 1),
        ("text", "Write to support@example.org for the data.", 2),  # page 2: kept
    ), "p1")
    texts = all_texts(doc)
    assert second_affiliation not in texts
    assert "aihuang@example.edu" not in texts
    assert texts == [ABSTRACT, PROSE, "Write to support@example.org for the data."]


def test_references_and_everything_after_are_excluded():
    doc = docling_items_to_document(items(
        ("section_header", TITLE, 1),
        ("section_header", "Abstract", 1),
        ("text", ABSTRACT, 1),
        ("section_header", "5 Conclusion", 2),
        ("text", PROSE, 2),
        ("section_header", "References", 3),
        ("text", REFERENCES[0], 3),
        ("section_header", APPENDIX[0], 4),
        ("text", APPENDIX[1], 4),
    ), "p1")
    assert [s.name for s in doc.sections] == ["Abstract", "5 Conclusion"]
    assert REFERENCES[0] not in all_texts(doc)
    assert APPENDIX[1] not in all_texts(doc)


def test_captions_kept_separately_and_page_furniture_dropped():
    caption = "Figure 1: Recall at each budget."
    doc = docling_items_to_document(items(
        ("section_header", TITLE, 1),
        ("section_header", "Abstract", 1),
        ("text", ABSTRACT, 1),
        ("caption", caption, 1),
        ("page_header", "Proceedings of a Workshop", 2),
        ("footnote", "1 Code is available online.", 2),
        ("list_item", "a bulleted contribution", 2),
        ("page_footer", "12", 2),
        ("table", "", 2),
    ), "p1")
    assert doc.captions == (caption,)
    assert all_texts(doc) == [ABSTRACT, "a bulleted contribution"]


def test_metadata_title_is_the_fallback():
    doc = docling_items_to_document(items(
        ("section_header", "Abstract", 1),
        ("text", ABSTRACT, 1),
    ), "p1", fallback_title="  A Title From Metadata ")
    assert doc.title == "A Title From Metadata"


# --- plain-text adapter ---------------------------------------------------------------


def test_plaintext_blocks_one_section_stop_at_references():
    doc = plaintext_blocks_to_document(
        [f"{TITLE}\n", "Abstract\n", f"{ABSTRACT}\n", "  \n", "References\n", REFERENCES[0]], "p1"
    )
    assert doc.source == "plaintext"
    assert len(doc.sections) == 1 and doc.sections[0].name == ""
    assert all_texts(doc) == [TITLE, "Abstract", ABSTRACT]


# --- file checks, plain-text mode, and the cache ---------------------------------------


@pytest.fixture
def cache(tmp_path):
    return ParsedCache(tmp_path / "parsed")


class FakeParser:
    name, version = "fake", "1"

    def __init__(self, rows=None, error=None):
        self.calls = 0
        self.rows = rows
        self.error = error

    def items(self, data, filename):
        self.calls += 1
        if self.error:
            raise self.error
        return items(*self.rows)


@pytest.mark.parametrize(
    "data",
    [b"This is a plain text file, not a PDF.", b"%PDF-1.7\n this is not really a PDF", b""],
)
def test_non_pdf_is_reported(data, cache):
    parser = FakeParser([("text", PROSE, 1)])
    with pytest.raises(ParseError, match="could not be parsed as a PDF"):
        parse_pdf(data, cache=cache, parser=parser)
    assert parser.calls == 0


def test_invalid_file_path_is_reported(tmp_path, cache):
    path = tmp_path / "notes.pdf"
    path.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(ParseError, match="notes.pdf could not be parsed as a PDF"):
        parse_pdf(path, mode="plaintext", cache=cache)


@pytest.mark.parametrize("mode", ["structured", "plaintext"])
def test_pdf_without_text_is_reported(mode, cache):
    parser = FakeParser([("text", PROSE, 1)])
    with pytest.raises(ParseError, match="No text could be extracted"):
        parse_pdf(blank_pdf(), mode=mode, cache=cache, parser=parser)
    assert parser.calls == 0


def test_plaintext_mode_on_generated_pdf(cache):
    doc = parse_pdf(sample_paper_pdf(columns=1), mode="plaintext", doc_id="sample", cache=cache)
    assert doc.id == "sample" and doc.source == "plaintext"
    assert len(doc.sections) == 1 and doc.sections[0].name == ""
    texts = all_texts(doc)
    # Reading order, with headings as plain blocks and nothing from the references on.
    expected = [TITLE, AUTHORS, AFFILIATION, EMAIL, "Abstract", ABSTRACT]
    for heading, paragraphs in SECTIONS:
        expected += [heading, *paragraphs]
    assert texts == expected


def test_structured_result_is_cached_by_content_hash(cache):
    parser = FakeParser([("section_header", TITLE, 1), ("section_header", "Abstract", 1),
                         ("text", ABSTRACT, 1)])
    data = sample_paper_pdf(columns=1)
    first = parse_pdf(data, doc_id="a", cache=cache, parser=parser)
    second = parse_pdf(data, doc_id="a", cache=cache, parser=parser)
    assert parser.calls == 1
    assert (cache.misses, cache.hits) == (1, 1)
    assert first == second
    other = sample_paper_pdf(columns=2)  # different content: parsed again
    parse_pdf(other, cache=cache, parser=parser)
    assert parser.calls == 2


def test_default_doc_id_uses_the_content_hash(cache):
    parser = FakeParser([("section_header", "Abstract", 1), ("text", ABSTRACT, 1)])
    doc = parse_pdf(sample_paper_pdf(), cache=cache, parser=parser)
    assert doc.id.startswith("pdf-") and len(doc.id) == 16


def test_parser_failure_is_reported_without_partial_document(cache):
    parser = FakeParser(error=RuntimeError("layout model crashed"))
    with pytest.raises(ParseError, match="could not be parsed as a PDF"):
        parse_pdf(sample_paper_pdf(), cache=cache, parser=parser)


def test_no_body_text_is_reported(cache):
    parser = FakeParser([("section_header", TITLE, 1), ("text", AUTHORS, 1)])
    with pytest.raises(ParseError, match="No body text"):
        parse_pdf(sample_paper_pdf(), cache=cache, parser=parser)


# --- Docling itself (pytest -m pdf) -----------------------------------------------------


def _check_sample(doc):
    assert doc.title == TITLE
    assert [s.name for s in doc.sections] == ["Abstract"] + [h for h, _ in SECTIONS]
    texts = all_texts(doc)
    assert texts == [ABSTRACT] + [p for _, ps in SECTIONS for p in ps]
    for line in (AUTHORS, AFFILIATION, EMAIL, *REFERENCES, APPENDIX[1]):
        assert not any(line in t for t in texts)


@pytest.mark.pdf
@pytest.mark.parametrize("columns", [1, 2])
def test_docling_on_generated_papers(columns, cache):
    _check_sample(parse_pdf(sample_paper_pdf(columns), doc_id=f"sample{columns}", cache=cache))


ARXIV_PDFS = Path(__file__).resolve().parents[1] / "cache" / "pdfs"
FRONT_MATTER = {
    # Two real arXiv papers from the parser spike; front-matter lines that must not
    # appear as body paragraphs (the second author block of 1503.00841 is placed
    # inside the introduction by Docling's reading order).
    "1503.00841": ("Robustly Leveraging Prior Knowledge in Text Classification",
                   ["Biao Liu", "Tsinghua University Haidian District, Beijing, China",
                    "liubiao2638@gmail.com", "aihuang@tsinghua.edu.cn"]),
    "2004.04721": ("Translation Artifacts in Cross-lingual Transfer Learning",
                   ["Mikel Artetxe, Gorka Labaka, Eneko Agirre", "HiTZ Center",
                    "University of the Basque Country (UPV/EHU)", "@ehu.eus"]),
}


@pytest.mark.pdf
@pytest.mark.parametrize("paper_id", sorted(FRONT_MATTER))
def test_docling_on_arxiv_papers(paper_id, cache):
    path = ARXIV_PDFS / f"{paper_id}.pdf"
    if not path.is_file():
        pytest.skip(f"{path} not downloaded (experiments/download_pdfs.py)")
    doc = parse_pdf(path, doc_id=paper_id, cache=cache)
    title, front_matter = FRONT_MATTER[paper_id]
    assert doc.title == title
    assert doc.sections[0].name == "Abstract"
    assert any(heading_key(s.name) == "introduction" for s in doc.sections)
    assert not any(heading_key(s.name) == "references" for s in doc.sections)
    for line in front_matter:
        assert not any(line in p.text and len(p.text.split()) < 40 for p in doc.paragraphs())


def test_title_labelled_as_text_is_the_last_resort():
    doc = docling_items_to_document(items(
        ("text", TITLE, 1),
        ("text", AUTHORS, 1),
        ("footnote", EMAIL, 1),
        ("section_header", "Abstract", 1),
        ("text", ABSTRACT, 1),
    ), "p1")
    assert doc.title == TITLE
    assert all_texts(doc) == [ABSTRACT]
    with_metadata = docling_items_to_document(items(
        ("text", TITLE, 1), ("section_header", "Abstract", 1), ("text", ABSTRACT, 1),
    ), "p1", fallback_title="Metadata Title")
    assert with_metadata.title == "Metadata Title"
