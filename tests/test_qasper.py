import json
from pathlib import Path

import pytest

from sarag.qasper import (
    AnswerType,
    answer_type_of,
    load_split,
    record_to_document,
    record_to_paper,
    record_to_questions,
)

RECORD = json.loads(
    (Path(__file__).parent / "fixtures" / "qasper_record.json").read_text(encoding="utf-8")
)


# --- 2.2: records to documents -------------------------------------------------


def test_document_sections_in_order_with_abstract_first():
    doc = record_to_document(RECORD)
    assert doc.id == "0000.00001"
    assert doc.title == "A Synthetic Paper on Testing"
    assert doc.source == "qasper"
    assert [s.name for s in doc.sections] == [
        "Abstract", "Introduction", "Method", "Method ::: Encoder", "", "Results",
    ]
    assert [s.index for s in doc.sections] == list(range(6))
    assert [p.text for p in doc.sections[0].paragraphs] == [RECORD["abstract"]]


def test_paragraph_text_is_verbatim_and_empty_paragraphs_are_skipped():
    doc = record_to_document(RECORD)
    intro = doc.sections[1]
    assert [p.text for p in intro.paragraphs] == [
        "Intro paragraph one is about English data.",
        "Intro paragraph two.",
    ]
    assert [p.index for p in intro.paragraphs] == [0, 1]  # re-indexed after the skip
    encoder = doc.sections[3]
    assert [p.text for p in encoder.paragraphs] == ["  The encoder uses BERT.  "]
    assert doc.sections[2].paragraphs == ()  # heading-only section kept
    assert doc.num_paragraphs == 1 + 2 + 0 + 1 + 1 + 1


def test_captions_are_kept_separately():
    doc = record_to_document(RECORD)
    assert doc.captions == ("Figure 1: Architecture of the system.", "Table 1: Results.")
    body = {p.text for p in doc.paragraphs()}
    assert not body & set(doc.captions)


# --- 2.3: questions and annotations --------------------------------------------


def questions_by_id():
    return {q.id: q for q in record_to_questions(RECORD)}


def test_all_four_answer_types():
    qs = questions_by_id()
    assert qs["q-extractive"].answer_types == (AnswerType.EXTRACTIVE, AnswerType.ABSTRACTIVE)
    assert qs["q-yes-no"].answer_types == (AnswerType.YES_NO, AnswerType.YES_NO)
    assert qs["q-unanswerable"].answer_types == (AnswerType.UNANSWERABLE,)
    assert qs["q-abstractive"].answer_types == (AnswerType.ABSTRACTIVE,)


def test_reference_answer_strings():
    qs = questions_by_id()
    assert [a.answer_text for a in qs["q-extractive"].annotations] == [
        "BERT, the encoder", "a BERT encoder",
    ]
    assert [a.answer_text for a in qs["q-yes-no"].annotations] == ["Yes", "No"]
    assert qs["q-unanswerable"].annotations[0].answer_text == "Unanswerable"
    assert qs["q-abstractive"].annotations[0].answer_text == "It reaches an F1 of 0.9."


def test_textual_vs_float_evidence():
    qs = questions_by_id()
    second = qs["q-extractive"].annotations[1]
    assert second.textual_evidence == ("  The encoder uses BERT.  ",)
    assert second.float_evidence == ("FLOAT SELECTED: Table 1: Results.",)
    float_only = qs["q-abstractive"].annotations[0]
    assert float_only.textual_evidence == ()
    assert float_only.float_evidence == ("FLOAT SELECTED: Table 1: Results.",)


def test_textual_evidence_matches_document_paragraphs():
    doc = record_to_document(RECORD)
    body = {p.text for p in doc.paragraphs()}
    for question in record_to_questions(RECORD):
        for annotation in question.annotations:
            assert set(annotation.textual_evidence) <= body


def test_unanswerable_flags():
    qs = questions_by_id()
    assert qs["q-unanswerable"].all_unanswerable
    assert qs["q-unanswerable"].annotations[0].unanswerable
    assert not qs["q-extractive"].all_unanswerable
    assert not any(a.unanswerable for a in qs["q-yes-no"].annotations)


def test_questions_keep_ids_and_order():
    paper = record_to_paper(RECORD)
    assert [q.id for q in paper.questions] == [
        "q-extractive", "q-yes-no", "q-unanswerable", "q-abstractive",
    ]
    assert all(q.paper_id == paper.document.id for q in paper.questions)
    assert paper.questions[1].text == "Do they evaluate on English data?"
    assert [a.annotation_id for a in paper.questions[0].annotations] == ["a-ext-1", "a-ext-2"]


def test_answer_type_precedence_and_missing_answer():
    base = {"unanswerable": False, "extractive_spans": [], "free_form_answer": "", "yes_no": None}
    # unanswerable wins over everything, extractive over free-form, free-form over yes/no
    assert answer_type_of({**base, "unanswerable": True, "extractive_spans": ["x"]}) is AnswerType.UNANSWERABLE
    assert answer_type_of({**base, "extractive_spans": ["x"], "free_form_answer": "y"}) is AnswerType.EXTRACTIVE
    assert answer_type_of({**base, "free_form_answer": "y", "yes_no": True}) is AnswerType.ABSTRACTIVE
    assert answer_type_of({**base, "yes_no": False}) is AnswerType.YES_NO
    with pytest.raises(ValueError):
        answer_type_of(base)


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError, match="split"):
        load_split("dev")


# --- Full-data checks (run with `pytest -m data`; downloads QASPER once) --------


@pytest.mark.data
def test_validation_split_counts():
    papers = load_split("validation")
    assert len(papers) == 281
    assert sum(len(p.questions) for p in papers) == 1005
    assert all(p.document.sections[0].name == "Abstract" for p in papers)
