"""Answer F1 compatible with the official QASPER evaluator (design D7, tasks 7.1, 7.2).

Attribution
-----------
:func:`normalize_answer` and :func:`token_f1_score` are ported from the official
QASPER evaluator, ``scripts/evaluator.py`` in ``allenai/qasper-led-baseline``
(https://github.com/allenai/qasper-led-baseline, Apache License 2.0), which in turn
takes them from the official SQuAD v1.1 evaluation script. The reference answer
strings and the answer-type precedence come from that evaluator's
``get_answers_and_evidence`` and are implemented in
:attr:`sarag.qasper.Annotation.answer_text` and :func:`sarag.qasper.answer_type_of`.
The maximum over annotators and the type of the best-matching annotator follow its
``evaluate`` function. A verbatim copy of the evaluator is kept in
``tests/fixtures/official_qasper_evaluator.py``; the tests check that this port gives
the same numbers.

Differences from the official script, none of which change a score:

* types are named after :class:`sarag.qasper.AnswerType` (``yes_no`` for the official
  ``boolean``, ``unanswerable`` for ``none``);
* :func:`token_f1_score` returns ``0.0`` instead of the integer ``0``;
* Evidence F1 is not computed (retrieval is measured by the Level 1 metrics instead);
* a question without a prediction is not handled here: callers score a failed
  generation as the empty answer, which has F1 0 against every reference, so it
  counts in the overall mean and under the first annotator's type (the official
  script counts a missing prediction in the overall mean only).

Best-matching annotator: the official script sorts ``(f1, type)`` pairs by F1 with a
stable sort, so on a tie the earliest annotator wins. :func:`score_answer` keeps that
rule.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from sarag.qasper import AnswerType, Question

ANSWER_TYPES: tuple[str, ...] = tuple(t.value for t in AnswerType)
"""``extractive``, ``abstractive``, ``yes_no``, ``unanswerable``."""

OFFICIAL_TYPE_NAMES: dict[str, str] = {
    AnswerType.EXTRACTIVE.value: "extractive",
    AnswerType.ABSTRACTIVE.value: "abstractive",
    AnswerType.YES_NO.value: "boolean",
    AnswerType.UNANSWERABLE.value: "none",
}
"""Our type name -> the official evaluator's type name."""


# --- ported from the official evaluator (SQuAD v1.1 normalisation and token F1) ----------


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def token_f1_score(prediction: str, ground_truth: str) -> float:
    """Token-level F1 between two normalised answers."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


# --- scoring one question ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnswerScore:
    f1: float
    """Maximum token F1 over the question's annotators."""
    answer_type: str
    """Type of the best-matching annotator (the earliest one on a tie)."""
    annotation_id: str
    per_annotator: tuple[float, ...]
    """F1 against each annotator, in annotation order."""


def score_answer(prediction: str, question: Question) -> AnswerScore:
    """Answer F1 of ``prediction`` for ``question``: the maximum over annotators."""
    if not question.annotations:
        raise ValueError(f"Question {question.id} has no annotations")
    f1s = tuple(token_f1_score(prediction, a.answer_text) for a in question.annotations)
    best = max(range(len(f1s)), key=lambda i: (f1s[i], -i))  # earliest annotator on a tie
    annotation = question.annotations[best]
    return AnswerScore(f1s[best], annotation.answer_type.value, annotation.annotation_id, f1s)


# --- aggregation -------------------------------------------------------------------------


def summarise_scores(scores: Iterable[tuple[float, str]]) -> dict[str, Any]:
    """Overall Answer F1 and F1 per answer type, each with its question count.

    ``scores`` holds one ``(f1, answer_type)`` pair per question. Every type is
    present in ``by_type``; a type with no questions has ``f1 = 0.0`` and ``n = 0``,
    as in the official evaluator.
    """
    by_type: dict[str, list[float]] = {t: [] for t in ANSWER_TYPES}
    overall: list[float] = []
    for f1, answer_type in scores:
        if answer_type not in by_type:
            raise ValueError(f"Unknown answer type {answer_type!r}; expected one of {ANSWER_TYPES}")
        overall.append(f1)
        by_type[answer_type].append(f1)

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "answer_f1": mean(overall),
        "n": len(overall),
        "by_type": {t: {"f1": mean(v), "n": len(v)} for t, v in by_type.items()},
    }


def evaluate_predictions(
    questions: Iterable[Question], predictions: Mapping[str, str]
) -> dict[str, Any]:
    """Score ``predictions`` (question id -> answer text) for every question given.

    A question without a prediction is scored as the empty answer and counted under
    ``missing``.
    """
    scores = []
    missing = 0
    for question in questions:
        if question.id not in predictions:
            missing += 1
        score = score_answer(predictions.get(question.id, ""), question)
        scores.append((score.f1, score.answer_type))
    return {**summarise_scores(scores), "missing": missing}
