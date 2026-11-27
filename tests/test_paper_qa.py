"""Single-paper QA pipeline used by the app (task group 10, paper-qa-app spec)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from conftest import hashing_embedder
from pdf_samples import SECTIONS, TITLE, sample_paper_pdf
from sarag import paper_qa
from sarag.chunking import strategy_ids
from sarag.llm import Completion
from sarag.parsing import Item, ParseError, ParsedCache
from sarag.retrieval import DenseRetriever

ROOT = Path(__file__).resolve().parents[1]
FINAL_CONFIGS = ROOT / "experiments" / "configs" / "final" / "level2"

INTRO = SECTIONS[0][1]
METHOD = SECTIONS[1][1]


class FakeParser:
    """Docling stand-in: the sample paper as labelled items."""

    name, version = "fake", "1"

    def __init__(self) -> None:
        self.calls = 0

    def items(self, data, filename):
        self.calls += 1
        rows = [("title", TITLE, 1, 50.0), ("section_header", "Abstract", 1, 120.0),
                ("text", "We study chunking of papers for retrieval of evidence passages.", 1, 140.0)]
        for heading, paragraphs in SECTIONS:
            rows.append(("section_header", heading, 1, None))
            rows.extend(("text", p, 1, None) for p in paragraphs)
        return [Item(*row) for row in rows]


class FakeClient:
    """Answers every question with ``reply`` and records the prompts."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages = []

    def complete(self, messages, **params):
        self.messages.append(messages)
        return Completion(self.reply, "deepseek-chat", "stop", {}, False, 1)


@pytest.fixture
def paper(tmp_path):
    return paper_qa.load_paper(sample_paper_pdf(), "sample.pdf",
                               cache=ParsedCache(tmp_path / "parsed"), parser=FakeParser())


@pytest.fixture
def retriever():
    return DenseRetriever(embedder=hashing_embedder)


# --- defaults --------------------------------------------------------------------


def test_strategies_cover_the_registry_with_sec_h_first():
    assert set(paper_qa.STRATEGIES) == set(strategy_ids()) == set(paper_qa.STRATEGY_PARAMS)
    assert paper_qa.STRATEGIES[0] == paper_qa.DEFAULT_STRATEGY == "SEC+H"
    assert paper_qa.DEFAULT_BUDGET == 1000


@pytest.mark.parametrize("strategy", ["F", "SEM", "P", "SEC", "SEC+H"])
def test_params_match_the_frozen_final_configs(strategy):
    config = yaml.safe_load((FINAL_CONFIGS / f"test_{strategy}_dense_B1000.yaml")
                            .read_text(encoding="utf-8"))
    assert config["chunking"]["strategy"] == strategy
    assert paper_qa.strategy_params(strategy) == config["chunking"]["params"]
    if strategy == paper_qa.DEFAULT_STRATEGY:
        assert config["retrieval"]["budget"] == paper_qa.DEFAULT_BUDGET


# --- upload ----------------------------------------------------------------------


def test_load_paper_reports_title_and_sections(paper):
    assert paper.title == TITLE
    assert paper.num_sections == 1 + len(SECTIONS)  # Abstract + numbered sections
    assert paper.document.source == "pdf-parser"
    assert paper.filename == "sample.pdf"
    assert [name for name, _ in paper_qa.section_overview(paper)][0] == "Abstract"


def test_load_paper_reports_an_unreadable_file(tmp_path):
    parser = FakeParser()
    with pytest.raises(ParseError, match="could not be parsed as a PDF"):
        paper_qa.load_paper(b"not a pdf", "notes.pdf", cache=ParsedCache(tmp_path), parser=parser)
    assert parser.calls == 0


def test_title_falls_back_to_the_file_name(paper):
    untitled = paper_qa.LoadedPaper(
        paper.document.__class__(paper.document.id, "", paper.document.sections,
                                 paper.document.captions, paper.document.source),
        "my-paper.pdf", paper.digest)
    assert untitled.title == "my-paper.pdf"


# --- index -----------------------------------------------------------------------


def test_build_index_uses_the_tuned_params(paper, retriever, counter):
    index = paper_qa.build_index(paper, "SEC+H", retriever, counter=counter)
    assert index.strategy == "SEC+H"
    assert index.params == {"target": 128, "max_tokens": 510}
    assert index.chunks and all(c.strategy == "SEC+H" for c in index.chunks)
    assert all(c.prefix.startswith(TITLE) for c in index.chunks)


def test_switching_strategy_changes_the_chunks(paper, retriever, counter):
    sec_h = paper_qa.build_index(paper, "SEC+H", retriever, counter=counter)
    fixed = paper_qa.build_index(paper, "F", retriever, counter=counter)
    assert {c.strategy for c in fixed.chunks} == {"F"}
    assert [c.text for c in fixed.chunks] != [c.text for c in sec_h.chunks]
    assert all(c.prefix == "" for c in fixed.chunks)


def test_sem_uses_the_retriever_embedder(paper, retriever, counter):
    index = paper_qa.build_index(paper, "SEM", retriever, counter=counter)
    assert index.chunks and {c.strategy for c in index.chunks} == {"SEM"}


# --- answers ---------------------------------------------------------------------


def test_ask_cites_blocks_by_section(paper, retriever, counter):
    index = paper_qa.build_index(paper, "P", retriever, counter=counter)
    client = FakeClient("section chunker [1][2] [9]")
    answer = paper_qa.ask(index, "  How does the section chunker merge paragraphs?  ", client,
                          budget=120, counter=counter)

    assert answer.question == "How does the section chunker merge paragraphs?"
    assert answer.answer == "section chunker"
    assert answer.cited == (1, 2) and answer.invalid == (9,)
    assert [e.number for e in answer.evidence] == list(range(1, len(answer.evidence) + 1))
    scores = [e.score for e in answer.evidence]
    assert scores == sorted(scores, reverse=True)
    assert sum(e.n_tokens for e in answer.evidence) <= 120
    top = answer.evidence[0]
    assert top.section_label == "2 Method" and top.text == METHOD[0]
    assert answer.labelled_answer().startswith(
        f"section chunker [1: 2 Method][2: {answer.evidence[1].section_label}]")
    assert "[9" not in answer.labelled_answer()
    assert [e.number for e in answer.cited_evidence()] == [1, 2]
    # the prompt shows the retrieved chunks as numbered blocks with section names
    prompt = client.messages[0][-1]["content"]
    assert prompt.startswith("Context:\n\n[1] Section: 2 Method\n")


def test_unanswerable_answer_has_no_citations(paper, retriever, counter):
    index = paper_qa.build_index(paper, "SEC+H", retriever, counter=counter)
    answer = paper_qa.ask(index, "Who funded the work?", FakeClient("Unanswerable"),
                          counter=counter)
    assert answer.answer == "Unanswerable" and answer.cited == ()
    assert answer.budget == 1000
    # the whole sample paper is smaller than the default budget: every chunk is retrieved
    assert len(answer.evidence) == len(index.chunks)
    assert all(e.prefix for e in answer.evidence)


def test_empty_question_is_rejected(paper, retriever, counter):
    index = paper_qa.build_index(paper, "P", retriever, counter=counter)
    with pytest.raises(ValueError, match="empty"):
        paper_qa.ask(index, "   ", FakeClient("x"), counter=counter)


# --- real Docling ------------------------------------------------------------------


@pytest.mark.pdf
def test_pipeline_on_a_parsed_pdf(tmp_path, retriever, counter):
    paper = paper_qa.load_paper(sample_paper_pdf(columns=2), "two-column.pdf",
                                cache=ParsedCache(tmp_path / "parsed"))
    assert paper.title == TITLE
    assert paper.num_sections >= len(SECTIONS)
    index = paper_qa.build_index(paper, "SEC+H", retriever, counter=counter)
    answer = paper_qa.ask(index, "What does the heading variant add?", FakeClient("A prefix [1]"),
                          counter=counter)
    assert answer.cited == (1,) and answer.evidence[0].section_names
