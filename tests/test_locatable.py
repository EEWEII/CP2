"""Locatable-evidence check for parsed documents (task 9.3, design D10, qasper-evaluation spec)."""

import json

import pytest

from pdf_samples import ABSTRACT, SECTIONS, TITLE, sample_paper_pdf
from sarag.config import ConfigError
from sarag.document import Document
from sarag.evaluation import (
    UNLOCATABLE,
    EvidenceLocator,
    restrict_to_locatable,
    select_evidence,
)
from sarag.level1 import load_records, resolve_level1_config
from sarag.qasper import AnswerType, QasperPaper
from test_evaluation import (
    EVIDENCE_A,
    EVIDENCE_B,
    annotation,
    l1_config,
    question,
    run,
    synthetic_paper,
)

MISSING = "This sentence about a held out benchmark exists only in the curated QASPER text."


def parsed_without(paper: QasperPaper, dropped: str) -> Document:
    """The paper's document as a parser might return it: one evidence paragraph lost."""
    sections = [(s.name, [p.text for p in s.paragraphs if p.text != dropped])
                for s in paper.document.sections]
    return Document.build(f"{paper.document.id}@pdf-parser", paper.document.title, sections,
                          source="pdf-parser")


# --- the check itself -------------------------------------------------------------------


def test_locator_finds_evidence_anywhere_in_the_document():
    doc = synthetic_paper().document
    locator = EvidenceLocator(doc)
    assert locator.is_locatable(EVIDENCE_A)
    assert locator.coverage(EVIDENCE_A) == 1.0
    assert not locator.is_locatable(MISSING)


def test_evidence_split_over_parsed_paragraphs_is_locatable():
    first, second = EVIDENCE_A[:40], EVIDENCE_A[40:]
    doc = Document.build("p", "T", [("Body", [first, "Unrelated words here.", second])],
                         source="pdf-parser")
    assert EvidenceLocator(doc).is_locatable(EVIDENCE_A)


def test_unlocatable_evidence_is_excluded_and_counted():
    paper = synthetic_paper()
    q = question(annotation([EVIDENCE_A, MISSING]), annotation([MISSING], aid="a2"))
    located = restrict_to_locatable(select_evidence(q, paper.document),
                                    EvidenceLocator(paper.document))
    assert located.checked == 3
    assert located.unlocatable == (MISSING, MISSING)
    assert located.evidence.exclusion is None
    # a2 has no locatable evidence left, so it drops out of the maximum
    assert [(a.annotation_id, a.evidence) for a in located.evidence.annotators] == [
        ("a1", (EVIDENCE_A,))
    ]


def test_question_with_only_unlocatable_evidence_is_excluded():
    paper = synthetic_paper()
    q = question(annotation([MISSING]))
    located = restrict_to_locatable(select_evidence(q, paper.document),
                                    EvidenceLocator(paper.document))
    assert located.evidence.exclusion == UNLOCATABLE
    assert located.unlocatable == (MISSING,)


def test_already_excluded_question_is_not_checked():
    paper = synthetic_paper()
    q = question(annotation(kind=AnswerType.UNANSWERABLE))
    located = restrict_to_locatable(select_evidence(q, paper.document),
                                    EvidenceLocator(paper.document))
    assert located.evidence.exclusion == "unanswerable"
    assert (located.checked, located.unlocatable) == (0, ())


# --- Level 1 runs -------------------------------------------------------------------------


def test_level1_recall_is_normalised_by_locatable_evidence(tmp_path, counter, monkeypatch):
    papers = [synthetic_paper("p1"), synthetic_paper("p2", "Other QA")]
    parsed = {p.document.id: parsed_without(p, EVIDENCE_B) for p in papers}
    monkeypatch.setattr("sarag.level1.load_documents", lambda papers, documents: parsed)
    config = l1_config(evaluation={"locatable": True})
    run_dir = run(tmp_path, counter, config, papers)

    records = {r["question_id"]: r for r in load_records(run_dir)}
    # q6's only usable evidence is EVIDENCE_B, which the parsed text lacks.
    assert records["p1-q6"]["exclusion"] == UNLOCATABLE
    assert records["p1-q6"]["locatability"] == {"checked": 1, "unlocatable": [EVIDENCE_B]}
    # q1: annotator a2 keeps EVIDENCE_A only, so its recall is over one entry.
    q1 = records["p1-q1"]
    assert q1["exclusion"] is None
    assert [a["evidence"] for a in q1["annotators"]] == [[EVIDENCE_A], [EVIDENCE_A]]
    assert q1["locatability"] == {"checked": 3, "unlocatable": [EVIDENCE_B]}

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["evaluated"] == 2
    assert summary["counts"]["excluded"]["unlocatable"] == 2
    assert summary["locatability"] == {
        "questions_checked": 4,
        "questions_with_unlocatable": 4,
        "questions_excluded_unlocatable": 2,
        "evidence_entries": 8,
        "unlocatable_entries": 4,
        "unlocatable_rate": 0.5,
        "unique_evidence": 4,
        "unique_unlocatable": 2,
        "unique_unlocatable_rate": 0.5,
    }
    # The chunks come from the parsed documents.
    assert all("@pdf-parser" in c["chunk_id"] for c in q1["retrieved"]["budget"])


def test_runs_without_the_check_are_unchanged(tmp_path, counter):
    summary = json.loads((run(tmp_path, counter) / "summary.json").read_text(encoding="utf-8"))
    assert "unlocatable" not in summary["counts"]["excluded"]
    assert "locatability" not in summary and "documents" not in summary
    assert all("locatability" not in r for r in load_records(run(tmp_path, counter)))


def _manifest(tmp_path, ids):
    path = tmp_path / "subset.json"
    path.write_text(json.dumps({"downloaded": [{"id": i} for i in ids], "failed": []}),
                    encoding="utf-8")
    return path


def test_documents_and_subset_are_resolved(tmp_path):
    cfg = resolve_level1_config(l1_config(
        documents={"source": "pdf-parser"},
        subset={"manifest": str(_manifest(tmp_path, ["p2", "p1"]))},
        evaluation={"locatable": True},
    ))
    assert cfg["documents"]["pdf_dir"] == "cache/pdfs"
    assert cfg["documents"]["parser"]["parser"] == "docling"
    assert cfg["subset"]["ids"] == ["p1", "p2"]


@pytest.mark.parametrize("change", [
    {"documents": {"source": "ocr"}},
    {"documents": {"source": "plaintext", "dpi": 300}},
    {"subset": {"manifest": "does/not/exist.json"}},
    {"evaluation": {"locatable": "yes"}},
])
def test_invalid_document_options_are_rejected(change):
    with pytest.raises(ConfigError):
        resolve_level1_config(l1_config(**change))


def test_plaintext_run_from_a_pdf_end_to_end(tmp_path, counter, monkeypatch):
    """A QASPER-like paper, its PDF parsed in plain-text mode, one locatable and one missing entry."""
    monkeypatch.chdir(tmp_path)  # the parsed-document cache goes to tmp_path/cache
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "s1.pdf").write_bytes(sample_paper_pdf(columns=2))
    method_paragraph = SECTIONS[1][1][0]
    doc = Document.build("s1", TITLE, [("Abstract", [ABSTRACT])]
                         + [(h, ps) for h, ps in SECTIONS] + [("Extra", [MISSING])])
    paper = QasperPaper(doc, (
        question(annotation([method_paragraph]), qid="s1-q1", paper="s1",
                 text="How does the section chunker merge paragraphs?"),
        question(annotation([MISSING]), qid="s1-q2", paper="s1"),
    ))
    config = l1_config(
        "F", chunking={"strategy": "F", "params": {"size": 64, "overlap": 0}},
        retrieval={"method": "bm25", "budget": 200, "top_k": [1]},
        documents={"source": "plaintext", "pdf_dir": str(pdf_dir)},
        subset={"manifest": str(_manifest(tmp_path, ["s1"]))},
        evaluation={"locatable": True},
    )
    run_dir = run(tmp_path, counter, config, [paper, synthetic_paper("other")])
    records = {r["question_id"]: r for r in load_records(run_dir)}
    assert set(records) == {"s1-q1", "s1-q2"}  # only the subset paper
    assert records["s1-q1"]["exclusion"] is None
    assert records["s1-q1"]["metrics"]["budget"]["evidence_recall"] == 1.0
    assert records["s1-q2"]["exclusion"] == UNLOCATABLE
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["documents"]["source"] == "plaintext"
    assert summary["documents"]["parser"]["parser"] == "pymupdf"
    assert summary["locatability"]["unlocatable_rate"] == 0.5
    assert (tmp_path / "cache" / "parsed").is_dir()
