"""Prompt builder, reference modes and citation parsing (tasks 6.3, 6.4).

Rendered prompts are compared with snapshot files in ``tests/snapshots/``. After
an intended prompt change, regenerate them with ``SARAG_UPDATE_SNAPSHOTS=1
pytest tests/test_generation.py`` and review the diff.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from sarag.chunking import Chunk, Span, chunk_document
from sarag.generation import (
    SYSTEM_PROMPTS,
    UNKNOWN_SECTION,
    ContextBlock,
    GenerationError,
    blocks_from_chunks,
    build_messages,
    clean_answer,
    display_section_name,
    generate_answer,
    oracle_blocks,
    parse_answer,
    render_messages,
)
from sarag.llm import Completion
from sarag.qasper import record_to_paper
from sarag.retrieval import ScoredChunk

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOTS = Path(__file__).parent / "snapshots"


@pytest.fixture(scope="module")
def paper():
    record = json.loads((FIXTURES / "qasper_record.json").read_text(encoding="utf-8"))
    return record_to_paper(record)


@pytest.fixture(scope="module")
def sech_chunks(paper, counter):
    return chunk_document(paper.document, "SEC+H", counter=counter)


def assert_snapshot(name, text):
    path = SNAPSHOTS / name
    if os.environ.get("SARAG_UPDATE_SNAPSHOTS") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    assert path.is_file(), f"Missing snapshot {path}; run with SARAG_UPDATE_SNAPSHOTS=1"
    assert text == path.read_text(encoding="utf-8")


def _scored(chunks, order):
    return [ScoredChunk(chunks[i], score=1.0 - 0.1 * r, rank=r) for r, i in enumerate(order, 1)]


# --- snapshots, one per mode --------------------------------------------------------


def test_snapshot_retrieval_mode(paper, sech_chunks):
    # Rank order differs from document order: blocks must follow the ranking.
    blocks = blocks_from_chunks(paper.document, _scored(sech_chunks, [2, 0, 3]))
    messages = build_messages(paper.questions[0].text, blocks, "retrieval")
    assert_snapshot("prompt_retrieval.txt", render_messages(messages))


def test_snapshot_oracle_mode(paper):
    blocks = oracle_blocks(paper.questions[0], paper.document)
    messages = build_messages(paper.questions[0].text, blocks, "oracle")
    assert_snapshot("prompt_oracle.txt", render_messages(messages))


def test_snapshot_no_context_mode(paper):
    messages = build_messages(paper.questions[1].text, mode="no-context")
    assert_snapshot("prompt_no_context.txt", render_messages(messages))


# --- prompt structure -------------------------------------------------------------


def test_blocks_numbered_in_rank_order_with_section_names(paper, sech_chunks):
    ranked = _scored(sech_chunks, [4, 1, 2])
    blocks = blocks_from_chunks(paper.document, ranked)
    assert [b.number for b in blocks] == [1, 2, 3]
    assert [b.chunk_id for b in blocks] == [sech_chunks[i].id for i in (4, 1, 2)]
    assert [b.section_names for b in blocks] == [("Results",), ("Introduction",),
                                                 ("Method > Encoder",)]
    user = build_messages("Q?", blocks)[1]["content"]
    first, second, third = (user.index(f"[{n}] Section: ") for n in (1, 2, 3))
    assert first < second < third
    assert "[1] Section: Results\n" in user


def test_sech_block_shows_heading_prefix(paper, sech_chunks):
    (block,) = blocks_from_chunks(paper.document, [sech_chunks[1]])
    assert block.text.startswith("A Synthetic Paper on Testing > Introduction\n")
    assert block.text == sech_chunks[1].embed_text


def test_untitled_and_nested_section_names():
    assert display_section_name("Method ::: Encoder") == "Method > Encoder"
    assert display_section_name("") == "(untitled section)"
    assert display_section_name("  Results ") == "Results"


def test_chunk_spanning_sections_lists_all(paper, counter):
    f_chunks = chunk_document(paper.document, "F", {"size": 64, "overlap": 8}, counter=counter)
    (block,) = blocks_from_chunks(paper.document, f_chunks[:1])
    assert len(block.section_names) > 1
    assert "; ".join(block.section_names) in build_messages("Q?", [block])[1]["content"]


def test_every_mode_shares_the_answer_contract():
    for mode in ("retrieval", "oracle", "no-context"):
        system = SYSTEM_PROMPTS[mode]
        assert 'exactly "Yes" or "No"' in system
        assert 'exactly "Unanswerable"' in system
        assert "shortest answer" in system


def test_no_context_mode_has_no_paper_content(paper):
    messages = build_messages(paper.questions[1].text, mode="no-context")
    assert messages[1]["content"] == "Question: Do they evaluate on English data?"
    for message in messages:
        assert paper.document.title not in message["content"]
        assert "Context" not in message["content"]
    with pytest.raises(GenerationError):
        build_messages("Q?", [ContextBlock(1, ("A",), "text")], mode="no-context")


def test_empty_context_is_explicit():
    user = build_messages("Q?", [], "retrieval")[1]["content"]
    assert user == "Context:\n\n(No context blocks.)\n\nQuestion: Q?"


def test_unknown_mode_and_misnumbered_blocks_raise():
    with pytest.raises(GenerationError, match="Unknown generation mode"):
        build_messages("Q?", mode="closed-book")
    with pytest.raises(GenerationError, match="numbered"):
        build_messages("Q?", [ContextBlock(2, ("A",), "text")])


def test_chunks_from_another_document_rejected(paper, sech_chunks):
    other = Chunk("x#P#0", "other-doc", "P", 0, "t", (Span(0, 0, 0, 1),), 1)
    with pytest.raises(GenerationError):
        blocks_from_chunks(paper.document, [sech_chunks[0], other])


# --- oracle -----------------------------------------------------------------------


def test_oracle_uses_gold_textual_evidence_in_document_order(paper):
    blocks = oracle_blocks(paper.questions[0], paper.document)
    # Both annotators cite the encoder paragraph (deduplicated); FLOAT SELECTED is dropped.
    assert [b.text for b in blocks] == ["The encoder uses BERT."]
    assert blocks[0].section_names == ("Method > Encoder",)
    assert blocks[0].provenance == (Span(3, 0, 2, 24),)


def test_oracle_skips_unanswerable_and_figure_only(paper):
    assert oracle_blocks(paper.questions[2], paper.document) == ()  # unanswerable
    assert oracle_blocks(paper.questions[3], paper.document) == ()  # FLOAT SELECTED only


def test_oracle_drops_headings_and_keeps_unlocated_evidence(paper):
    from sarag.qasper import Annotation, AnswerType, Question

    annotation = Annotation("a", AnswerType.ABSTRACTIVE, (), "x", None,
                            ("Results", "Intro paragraph two.", "Text not in the paper."), ())
    question = Question("q", paper.document.id, "Q?", (annotation,))
    blocks = oracle_blocks(question, paper.document)
    assert [b.text for b in blocks] == ["Intro paragraph two.", "Text not in the paper."]
    assert blocks[1].section_names == (UNKNOWN_SECTION,) and blocks[1].provenance == ()


# --- citations (task 6.4) ---------------------------------------------------------


def _blocks(n):
    return [
        ContextBlock(i, (f"Section {i}",), f"text {i}", (Span(i, 0, 0, 6),), f"doc#SEC#{i}")
        for i in range(1, n + 1)
    ]


def test_bert_and_elmo_citations():
    parsed = parse_answer("BERT and ELMo [1][3]", _blocks(3))
    assert parsed.text == "BERT and ELMo"
    assert [c.number for c in parsed.citations] == [1, 3]
    assert parsed.citations[1].chunk_id == "doc#SEC#3"
    assert parsed.citations[1].section_names == ("Section 3",)
    assert parsed.citations[1].provenance == (Span(3, 0, 0, 6),)
    assert parsed.invalid == ()


def test_out_of_range_citation_dropped():
    parsed = parse_answer("SQuAD [2][7]", _blocks(5))
    assert parsed.text == "SQuAD"
    assert [c.number for c in parsed.citations] == [2]
    assert parsed.invalid == (7,)
    assert "[7]" not in parsed.text


def test_marker_zero_is_invalid():
    parsed = parse_answer("Yes [0]", _blocks(2))
    assert parsed.text == "Yes" and parsed.citations == () and parsed.invalid == (0,)


def test_marker_lists_ranges_and_duplicates():
    parsed = parse_answer("A [1, 3] and B [2-4] again [1]", _blocks(4))
    assert [c.number for c in parsed.citations] == [1, 3, 2, 4]
    assert parsed.text == "A and B again"


def test_clean_answer_tidies_punctuation_and_whitespace():
    assert clean_answer("  BERT [2].  ") == "BERT."
    assert clean_answer("Unanswerable") == "Unanswerable"
    assert clean_answer("F1 of 0.9 [1], accuracy [2]") == "F1 of 0.9, accuracy"
    assert clean_answer("[1] BERT") == "BERT"


def test_special_answers_take_the_exact_contract_form():
    assert clean_answer("No.") == "No"
    assert clean_answer("yes [1]") == "Yes"
    assert clean_answer("Unanswerable.") == "Unanswerable"
    assert clean_answer("No, they do not.") == "No, they do not."  # not a bare answer


def test_brackets_without_numbers_are_kept():
    assert clean_answer("the [CLS] token [1]") == "the [CLS] token"


def test_no_context_answers_have_no_citations():
    parsed = parse_answer("Yes [1]", [])
    assert parsed.text == "Yes" and parsed.citations == () and parsed.invalid == (1,)


# --- end to end with a fake client ----------------------------------------------------


def test_generate_answer_parses_completion(paper, sech_chunks):
    seen = []

    def complete(messages):
        seen.append(messages)
        return Completion("BERT [1]", "deepseek-chat", "stop", {"completion_tokens": 3}, False, 1)

    blocks = blocks_from_chunks(paper.document, [sech_chunks[2]])
    result = generate_answer(SimpleNamespace(complete=complete), paper.questions[0].text, blocks)
    assert result.answer.text == "BERT"
    assert result.answer.citations[0].chunk_id == sech_chunks[2].id
    assert list(result.messages) == seen[0]
