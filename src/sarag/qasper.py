"""QASPER loading: records to documents, questions and annotations.

Records are read in the Hugging Face column layout of ``allenai/qasper``
(``qas`` and ``full_text`` are dicts of parallel lists). The field mapping is
documented in ``docs/data.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from sarag.document import ABSTRACT_SECTION_NAME, Document

DATASET_NAME = "allenai/qasper"
# Commit of the auto-converted parquet branch (refs/convert/parquet). The main
# branch only ships a loading script, which current `datasets` no longer runs.
# Pinning the commit keeps the data fixed even if the conversion is regenerated.
PARQUET_REVISION = "06806e4608976fc2fac0a090ac425d5b2b29caf4"
SPLITS: tuple[str, ...] = ("train", "validation", "test")
FLOAT_EVIDENCE_MARKER = "FLOAT SELECTED"


class AnswerType(str, Enum):
    EXTRACTIVE = "extractive"
    ABSTRACTIVE = "abstractive"
    YES_NO = "yes_no"
    UNANSWERABLE = "unanswerable"


def is_float_evidence(evidence: str) -> bool:
    """Figure/table evidence; uses the same test as the official QASPER evaluator."""
    return FLOAT_EVIDENCE_MARKER in evidence


@dataclass(frozen=True, slots=True)
class Annotation:
    """One annotator's answer to a question."""

    annotation_id: str
    answer_type: AnswerType
    extractive_spans: tuple[str, ...]
    free_form_answer: str
    yes_no: bool | None
    evidence: tuple[str, ...]
    highlighted_evidence: tuple[str, ...]

    @property
    def unanswerable(self) -> bool:
        return self.answer_type is AnswerType.UNANSWERABLE

    @property
    def answer_text(self) -> str:
        """Reference answer string, built as in the official QASPER evaluator."""
        if self.answer_type is AnswerType.UNANSWERABLE:
            return "Unanswerable"
        if self.answer_type is AnswerType.EXTRACTIVE:
            return ", ".join(self.extractive_spans)
        if self.answer_type is AnswerType.ABSTRACTIVE:
            return self.free_form_answer
        return "Yes" if self.yes_no else "No"

    @property
    def textual_evidence(self) -> tuple[str, ...]:
        """Evidence paragraphs from the paper text (figure/table evidence removed)."""
        return tuple(e for e in self.evidence if not is_float_evidence(e))

    @property
    def float_evidence(self) -> tuple[str, ...]:
        """Evidence entries marked ``FLOAT SELECTED`` (figures and tables)."""
        return tuple(e for e in self.evidence if is_float_evidence(e))


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    paper_id: str
    text: str
    annotations: tuple[Annotation, ...]

    @property
    def all_unanswerable(self) -> bool:
        """True when every annotator marked the question unanswerable."""
        return bool(self.annotations) and all(a.unanswerable for a in self.annotations)

    @property
    def answer_types(self) -> tuple[AnswerType, ...]:
        return tuple(a.answer_type for a in self.annotations)


@dataclass(frozen=True, slots=True)
class QasperPaper:
    document: Document
    questions: tuple[Question, ...]


def answer_type_of(answer: Mapping[str, Any]) -> AnswerType:
    """Answer type with the official evaluator's precedence.

    unanswerable > extractive spans > free-form answer > yes/no.
    """
    if answer["unanswerable"]:
        return AnswerType.UNANSWERABLE
    if answer["extractive_spans"]:
        return AnswerType.EXTRACTIVE
    if answer["free_form_answer"]:
        return AnswerType.ABSTRACTIVE
    if answer["yes_no"] is not None:
        return AnswerType.YES_NO
    raise ValueError("QASPER annotation contains no answer")


def record_to_document(record: Mapping[str, Any]) -> Document:
    """Convert a QASPER record into a :class:`Document` with source ``qasper``.

    The abstract becomes section 0 (``Abstract``). Full-text sections follow in
    order with names kept verbatim (a missing name becomes ``""``), and sections
    with no paragraphs are kept. Empty or whitespace-only paragraphs are dropped;
    all other paragraph strings are kept verbatim. Captions go to ``captions``.
    """
    full_text = record["full_text"]
    sections: list[tuple[str, list[str]]] = [
        (ABSTRACT_SECTION_NAME, _non_empty([record["abstract"]]))
    ]
    for name, paragraphs in zip(full_text["section_name"], full_text["paragraphs"], strict=True):
        sections.append((name or "", _non_empty(paragraphs)))
    captions = record.get("figures_and_tables", {}).get("caption", [])
    return Document.build(
        id=record["id"],
        title=record["title"],
        sections=sections,
        captions=[c for c in captions if c],
        source="qasper",
    )


def record_to_questions(record: Mapping[str, Any]) -> tuple[Question, ...]:
    qas = record["qas"]
    questions = []
    for text, question_id, answers in zip(
        qas["question"], qas["question_id"], qas["answers"], strict=True
    ):
        annotations = tuple(
            Annotation(
                annotation_id=annotation_id,
                answer_type=answer_type_of(answer),
                extractive_spans=tuple(answer["extractive_spans"]),
                free_form_answer=answer["free_form_answer"],
                yes_no=answer["yes_no"],
                evidence=tuple(answer["evidence"]),
                highlighted_evidence=tuple(answer["highlighted_evidence"]),
            )
            for answer, annotation_id in zip(
                answers["answer"], answers["annotation_id"], strict=True
            )
        )
        questions.append(Question(question_id, record["id"], text, annotations))
    return tuple(questions)


def record_to_paper(record: Mapping[str, Any]) -> QasperPaper:
    return QasperPaper(record_to_document(record), record_to_questions(record))


def load_split(
    split: str,
    cache_dir: str | Path | None = None,
    revision: str = PARQUET_REVISION,
) -> list[QasperPaper]:
    """Load one QASPER split from Hugging Face (downloaded once, then cached)."""
    if split not in SPLITS:
        raise ValueError(f"Unknown QASPER split {split!r}; expected one of {SPLITS}")
    from datasets import load_dataset  # heavy import, only needed here

    dataset = load_dataset(
        DATASET_NAME,
        split=split,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    return [record_to_paper(record) for record in dataset]


def _non_empty(paragraphs: list[str]) -> list[str]:
    return [p for p in paragraphs if p and p.strip()]
