"""Level 1 retrieval evaluation (design D5, qasper-evaluation spec).

**Evidence coverage.** Evidence and retrieved content are normalised the same
way (NFKC, lower-case, word tokens). Each retrieved chunk's *content* text (never
its heading prefix) is aligned with an evidence paragraph using
``difflib.SequenceMatcher`` matching blocks, and the evidence token positions
matched by any chunk are combined:

    cov(e) = |positions of e matched by some retrieved chunk| / |tokens of e|

Matching blocks shorter than ``min_match`` tokens are ignored, so scattered
function words ("the", "of") shared with unrelated text do not add up across
chunks.

**Metrics** per annotator, then the maximum over annotators:

* Evidence Recall: fraction of the annotator's evidence with ``cov >= tau``.
* Any-Hit: 1 if at least one evidence paragraph has ``cov >= tau``.
* MRR: ``1 / rank`` of the first chunk that *alone* covers some evidence
  paragraph to ``tau``; 0 if there is none.

**Which evidence counts.** Only textual evidence (``FLOAT SELECTED`` entries
removed) that is not a section heading. Annotators who marked the question
unanswerable, or have no such evidence, are left out of the maximum. A question
with no usable annotator is excluded, with one reason (see :data:`EXCLUSIONS`).

Per-chunk matching blocks are stored in the run records, so metrics at any
threshold or cut can be recomputed later without retrieval (:func:`metrics_at`).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from sarag.chunking import NESTED_SECTION_MARKER
from sarag.document import Document
from sarag.qasper import Question

DEFAULT_TAU = 0.5
DEFAULT_THRESHOLDS = (0.3, 0.5, 0.8)
DEFAULT_MIN_MATCH = 3

EXCLUSIONS = ("unanswerable", "no_evidence", "figure_table_only", "heading_only")
"""Exclusion reasons, in the order they are checked."""

Block = tuple[int, int]  # (start in evidence tokens, length)

_WORD = re.compile(r"\w+")


# --- coverage -------------------------------------------------------------------


def normalise_tokens(text: str) -> list[str]:
    """NFKC, lower-cased word tokens (whitespace and punctuation dropped)."""
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def matching_blocks(
    evidence_tokens: Sequence[str], content_tokens: Sequence[str], min_match: int = DEFAULT_MIN_MATCH
) -> list[Block]:
    """In-order matches of evidence tokens within content tokens, as (start, length) in the evidence."""
    if not evidence_tokens or not content_tokens:
        return []
    matcher = SequenceMatcher(None, evidence_tokens, content_tokens, autojunk=False)
    return [(m.a, m.size) for m in matcher.get_matching_blocks() if m.size >= max(1, min_match)]


def covered_fraction(n_tokens: int, block_lists: Iterable[Sequence[Block]]) -> float:
    """Fraction of ``n_tokens`` evidence positions covered by the union of the blocks."""
    if n_tokens == 0:
        return 0.0
    covered = set()
    for blocks in block_lists:
        for start, length in blocks:
            covered.update(range(start, start + length))
    return len(covered) / n_tokens


def evidence_coverage(
    evidence: str, contents: Sequence[str], min_match: int = DEFAULT_MIN_MATCH
) -> float:
    """Coverage of one evidence paragraph by the union of retrieved content texts."""
    tokens = normalise_tokens(evidence)
    return covered_fraction(
        len(tokens), (matching_blocks(tokens, normalise_tokens(c), min_match) for c in contents)
    )


# --- evidence selection and exclusions --------------------------------------------


def _strip_heading(text: str) -> str:
    text = text.strip()
    if text.endswith(":"):
        text = text[:-1].rstrip()
    return text


def section_heading_names(doc: Document) -> frozenset[str]:
    """Every section name and the last ``:::`` part of each, stripped."""
    names = set()
    for section in doc.sections:
        full = section.name.strip()
        if full:
            names.add(full)
            names.add(full.rsplit(NESTED_SECTION_MARKER, 1)[-1].strip())
    names.discard("")
    return frozenset(names)


def is_heading_evidence(entry: str, headings: frozenset[str]) -> bool:
    """True when ``entry``, trimmed and without a trailing colon, is a section heading."""
    stripped = _strip_heading(entry)
    return bool(stripped) and stripped in headings


@dataclass(frozen=True, slots=True)
class AnnotatorEvidence:
    annotation_id: str
    evidence: tuple[str, ...]
    """Textual, non-heading evidence used for the metrics."""
    removed_headings: int


@dataclass(frozen=True, slots=True)
class QuestionEvidence:
    exclusion: str | None
    """``None`` when the question is evaluated, else one of :data:`EXCLUSIONS`."""
    annotators: tuple[AnnotatorEvidence, ...]
    """Annotators with usable evidence (empty when excluded)."""
    removed_headings: int
    """Heading entries removed across all answerable annotators."""


def select_evidence(question: Question, doc: Document) -> QuestionEvidence:
    """Usable evidence per annotator, or the reason the question is excluded."""
    if question.all_unanswerable:
        return QuestionEvidence("unanswerable", (), 0)
    headings = section_heading_names(doc)
    answerable = [a for a in question.annotations if not a.unanswerable]
    usable, removed_total, any_evidence, any_heading = [], 0, False, False
    for annotation in answerable:
        any_evidence |= bool(annotation.evidence)
        kept = tuple(e for e in annotation.textual_evidence if not is_heading_evidence(e, headings))
        removed = len(annotation.textual_evidence) - len(kept)
        removed_total += removed
        any_heading |= removed > 0
        if kept:
            usable.append(AnnotatorEvidence(annotation.annotation_id, kept, removed))
    if usable:
        return QuestionEvidence(None, tuple(usable), removed_total)
    if not any_evidence:
        reason = "no_evidence"
    elif any_heading:
        reason = "heading_only"
    else:
        reason = "figure_table_only"
    return QuestionEvidence(reason, (), removed_total)


# --- locatable evidence (RQ4, design D10) -------------------------------------------

UNLOCATABLE = "unlocatable"
"""Exclusion reason when none of a question's evidence can be found in the document."""


class EvidenceLocator:
    """Whether gold evidence can be found anywhere in a (parsed) document.

    An evidence entry is *locatable* when its coverage (D5, unchanged) against all
    of the document's paragraphs together reaches ``tau``. Parsed PDFs can lack
    text that QASPER has (a different arXiv version, text lost by the parser), and
    such evidence cannot be retrieved by any chunker, so it is left out of recall.
    """

    def __init__(self, doc: Document, tau: float = DEFAULT_TAU,
                 min_match: int = DEFAULT_MIN_MATCH) -> None:
        self.tau = tau
        self.min_match = min_match
        self._contents = [normalise_tokens(p.text) for p in doc.paragraphs()]
        self._memo: dict[str, float] = {}

    def coverage(self, evidence: str) -> float:
        if evidence not in self._memo:
            tokens = normalise_tokens(evidence)
            self._memo[evidence] = covered_fraction(
                len(tokens), (matching_blocks(tokens, c, self.min_match) for c in self._contents)
            )
        return self._memo[evidence]

    def is_locatable(self, evidence: str) -> bool:
        return self.coverage(evidence) >= self.tau


@dataclass(frozen=True, slots=True)
class LocatedEvidence:
    evidence: QuestionEvidence
    """Evidence restricted to locatable entries; excluded as ``unlocatable`` if none is left."""
    checked: int
    """Evidence entries checked, over all usable annotators."""
    unlocatable: tuple[str, ...]
    """Entries (per annotator, in order) that could not be found in the document."""


def restrict_to_locatable(selected: QuestionEvidence, locator: EvidenceLocator) -> LocatedEvidence:
    """Keep only locatable evidence; annotators left without evidence drop out of the maximum."""
    if selected.exclusion is not None:
        return LocatedEvidence(selected, 0, ())
    kept_annotators, unlocatable, checked = [], [], 0
    for annotator in selected.annotators:
        checked += len(annotator.evidence)
        kept = tuple(e for e in annotator.evidence if locator.is_locatable(e))
        unlocatable.extend(e for e in annotator.evidence if e not in kept)
        if kept:
            kept_annotators.append(
                AnnotatorEvidence(annotator.annotation_id, kept, annotator.removed_headings)
            )
    if kept_annotators:
        restricted = QuestionEvidence(None, tuple(kept_annotators), selected.removed_headings)
    else:
        restricted = QuestionEvidence(UNLOCATABLE, (), selected.removed_headings)
    return LocatedEvidence(restricted, checked, tuple(unlocatable))


# --- per-question scoring ---------------------------------------------------------


def score_evidence(
    evidence: Sequence[str], contents: Sequence[str], min_match: int = DEFAULT_MIN_MATCH
) -> list[dict[str, Any]]:
    """For each evidence entry: its token count and the matching blocks of every content text."""
    content_tokens = [normalise_tokens(c) for c in contents]
    scored = []
    for entry in evidence:
        tokens = normalise_tokens(entry)
        scored.append(
            {
                "n_tokens": len(tokens),
                "blocks": [
                    [list(b) for b in matching_blocks(tokens, ct, min_match)] for ct in content_tokens
                ],
            }
        )
    return scored


def annotator_metrics(
    evidence: Sequence[Mapping[str, Any]], tau: float, n_chunks: int | None = None
) -> dict[str, float]:
    """Recall, Any-Hit and MRR of one annotator from stored blocks, over the first ``n_chunks``."""
    if not evidence:
        raise ValueError("An annotator without usable evidence has no metrics")
    hits, first_rank = [], None
    for entry in evidence:
        blocks = entry["blocks"][:n_chunks]
        n = entry["n_tokens"]
        hits.append(covered_fraction(n, blocks) >= tau)
        for rank, chunk_blocks in enumerate(blocks, start=1):
            if covered_fraction(n, [chunk_blocks]) >= tau:
                first_rank = rank if first_rank is None else min(first_rank, rank)
                break
    return {
        "evidence_recall": sum(hits) / len(hits),
        "any_hit": float(any(hits)),
        "mrr": 0.0 if first_rank is None else 1.0 / first_rank,
    }


METRIC_NAMES = ("evidence_recall", "any_hit", "mrr")


def question_metrics(
    annotators: Sequence[Sequence[Mapping[str, Any]]], tau: float, n_chunks: int | None = None
) -> dict[str, float]:
    """Each metric computed per annotator, then the maximum across annotators."""
    per_annotator = [annotator_metrics(a, tau, n_chunks) for a in annotators]
    return {name: max(m[name] for m in per_annotator) for name in METRIC_NAMES}


# --- recomputation from saved records --------------------------------------------


def record_metrics(record: Mapping[str, Any], tau: float) -> dict[str, dict[str, float]]:
    """Metrics of one evaluated ``per_question.jsonl`` record at ``tau``, for every cut.

    Cuts are ``"budget"`` and ``"top_<k>"`` for each k in the record. No retrieval is
    performed: everything comes from the stored matching blocks.
    """
    cuts: dict[str, dict[str, float]] = {}
    budget = [a["budget"] for a in record["annotators"]]
    cuts["budget"] = question_metrics(budget, tau)
    top = [a["top_k"] for a in record["annotators"]]
    for k in record["top_k"]:
        cuts[f"top_{k}"] = question_metrics(top, tau, n_chunks=k)
    return cuts


def metrics_at(records: Iterable[Mapping[str, Any]], tau: float) -> dict[str, dict[str, float]]:
    """Mean metrics over evaluated records at ``tau``, per cut."""
    sums: dict[str, dict[str, float]] = {}
    n = 0
    for record in records:
        if record.get("exclusion") is not None:
            continue
        n += 1
        for cut, values in record_metrics(record, tau).items():
            target = sums.setdefault(cut, dict.fromkeys(METRIC_NAMES, 0.0))
            for name in METRIC_NAMES:
                target[name] += values[name]
    if n == 0:
        return {}
    return {cut: {name: v / n for name, v in values.items()} for cut, values in sums.items()}
