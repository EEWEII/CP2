"""Answer F1 port and answer-type breakdown (tasks 7.1, 7.2).

The reference is the official QASPER evaluator, kept verbatim in
``tests/fixtures/official_qasper_evaluator.py``. It is run as a script on a fixture
prediction file, and (with ``pytest -m data``) imported and compared on the whole
validation split.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from sarag.answer_eval import (
    ANSWER_TYPES,
    OFFICIAL_TYPE_NAMES,
    evaluate_predictions,
    normalize_answer,
    score_answer,
    summarise_scores,
    token_f1_score,
)
from sarag.qasper import Annotation, AnswerType, Question, record_to_paper

FIXTURES = Path(__file__).parent / "fixtures"
OFFICIAL = FIXTURES / "official_qasper_evaluator.py"


def official_gold(records):
    """HF column-layout records -> the released JSON layout the official script reads."""
    gold = {}
    for record in records:
        qas = record["qas"]
        gold[record["id"]] = {"qas": [
            {
                "question_id": qid,
                "question": text,
                "answers": [
                    {"answer": answer, "annotation_id": aid}
                    for answer, aid in zip(answers["answer"], answers["annotation_id"], strict=True)
                ],
            }
            for text, qid, answers in zip(qas["question"], qas["question_id"], qas["answers"],
                                          strict=True)
        ]}
    return gold


def official_to_ours(output):
    """Official evaluator output in our naming: overall F1 and F1 per type."""
    by_type = {ours: output["Answer F1 by type"][theirs] for ours, theirs in OFFICIAL_TYPE_NAMES.items()}
    return output["Answer F1"], by_type


def our_numbers(summary):
    return summary["answer_f1"], {t: v["f1"] for t, v in summary["by_type"].items()}


@pytest.fixture(scope="module")
def record():
    return json.loads((FIXTURES / "qasper_record.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def questions(record):
    return {q.id: q for q in record_to_paper(record).questions}


def ann(kind, aid, spans=(), free="", yes_no=None):
    return Annotation(aid, kind, tuple(spans), free, yes_no, ("Some evidence.",), ())


# --- the official evaluator as reference ------------------------------------------------


def test_matches_official_evaluator_on_fixture_prediction_file(tmp_path, record, questions):
    predictions_file = FIXTURES / "qasper_predictions.jsonl"
    gold_file = tmp_path / "gold.json"
    gold_file.write_text(json.dumps(official_gold([record])), encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(OFFICIAL), "--predictions", str(predictions_file),
         "--gold", str(gold_file)],
        capture_output=True, text=True, check=True,
    )
    official = json.loads(out.stdout)
    assert official["Missing predictions"] == 0

    lines = predictions_file.read_text(encoding="utf-8").splitlines()
    predictions = {p["question_id"]: p["predicted_answer"] for p in map(json.loads, lines)}
    ours = evaluate_predictions(questions.values(), predictions)

    expected_f1, expected_by_type = official_to_ours(official)
    f1, by_type = our_numbers(ours)
    assert f1 == pytest.approx(expected_f1, abs=1e-12)
    assert by_type == pytest.approx(expected_by_type, abs=1e-12)
    assert 0 < f1 < 1  # the fixture has both exact and partial matches
    assert ours["missing"] == 0


@pytest.mark.parametrize("pred, gold", [
    ("The BERT encoder", "BERT, the encoder"),
    ("an F1 of 0.9", "It reaches an F1 of 0.9."),
    ("Yes", "No"),
    ("", "Unanswerable"),
    ("a the an", "the"),
    ("BERT BERT ELMo", "BERT ELMo ELMo"),
])
def test_token_f1_matches_official(pred, gold):
    spec = importlib.util.spec_from_file_location("official_qasper_evaluator", OFFICIAL)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    assert normalize_answer(pred) == official.normalize_answer(pred)
    assert token_f1_score(pred, gold) == pytest.approx(official.token_f1_score(pred, gold))


# --- spec scenarios ------------------------------------------------------------------------


def test_exact_yes_no_match(questions):
    score = score_answer("Yes", questions["q-yes-no"])
    assert score.per_annotator == (1.0, 0.0)
    assert score.f1 == 1.0 and score.answer_type == "yes_no"


def test_unanswerable_match(questions):
    score = score_answer("Unanswerable", questions["q-unanswerable"])
    assert score.f1 == 1.0 and score.answer_type == "unanswerable"


def test_normalisation_ignores_case_punctuation_and_articles():
    assert normalize_answer("The  BERT, encoder!") == "bert encoder"
    assert token_f1_score("No.", "No") == 1.0
    assert token_f1_score("bert", "BERT and ELMo") == pytest.approx(2 * 1 * (1 / 3) / (4 / 3))


# --- best-matching annotator and type breakdown (task 7.2) ---------------------------------


def test_type_comes_from_the_best_matching_annotator():
    q = Question("q", "p", "Which encoder?", (
        ann(AnswerType.EXTRACTIVE, "a1", spans=["a recurrent network"]),
        ann(AnswerType.ABSTRACTIVE, "a2", free="BERT"),
    ))
    score = score_answer("BERT", q)
    assert (score.f1, score.answer_type, score.annotation_id) == (1.0, "abstractive", "a2")


def test_tie_goes_to_the_earliest_annotator(questions):
    # "The BERT encoder" matches both "BERT, the encoder" and "a BERT encoder" exactly.
    score = score_answer("The BERT encoder", questions["q-extractive"])
    assert score.per_annotator == (1.0, 1.0)
    assert (score.answer_type, score.annotation_id) == ("extractive", "a-ext-1")


def test_no_match_uses_the_first_annotator_type():
    q = Question("q", "p", "Is it?", (ann(AnswerType.YES_NO, "a1", yes_no=True),
                                       ann(AnswerType.UNANSWERABLE, "a2")))
    score = score_answer("", q)
    assert (score.f1, score.answer_type) == (0.0, "yes_no")


def test_per_type_breakdown_covers_all_four_types(questions):
    predictions = {"q-extractive": "BERT", "q-yes-no": "Yes", "q-unanswerable": "Unanswerable",
                   "q-abstractive": "an F1 of 0.9"}
    summary = evaluate_predictions(questions.values(), predictions)
    assert set(summary["by_type"]) == set(ANSWER_TYPES)
    assert {t: v["n"] for t, v in summary["by_type"].items()} == {
        "extractive": 1, "abstractive": 1, "yes_no": 1, "unanswerable": 1}
    assert summary["n"] == 4
    assert summary["by_type"]["yes_no"]["f1"] == 1.0
    assert summary["by_type"]["unanswerable"]["f1"] == 1.0
    extractive = token_f1_score("BERT", "BERT, the encoder")
    abstractive = token_f1_score("an F1 of 0.9", "It reaches an F1 of 0.9.")
    assert summary["by_type"]["extractive"]["f1"] == pytest.approx(extractive)
    assert summary["by_type"]["abstractive"]["f1"] == pytest.approx(abstractive)
    assert summary["answer_f1"] == pytest.approx((extractive + abstractive + 2) / 4)


def test_summarise_scores_counts_empty_types_and_rejects_unknown_types():
    summary = summarise_scores([(1.0, "yes_no"), (0.5, "yes_no")])
    assert summary["by_type"]["yes_no"] == {"f1": 0.75, "n": 2}
    assert summary["by_type"]["extractive"] == {"f1": 0.0, "n": 0}
    with pytest.raises(ValueError, match="boolean"):
        summarise_scores([(1.0, "boolean")])


def test_missing_prediction_scores_zero(questions):
    summary = evaluate_predictions(questions.values(), {"q-yes-no": "Yes"})
    assert summary["missing"] == 3
    assert summary["answer_f1"] == pytest.approx(0.25)


# --- whole validation split (needs the QASPER download) ------------------------------------


@pytest.mark.data
def test_matches_official_evaluator_on_validation():
    from datasets import load_dataset

    from sarag.qasper import DATASET_NAME, PARQUET_REVISION

    records = list(load_dataset(DATASET_NAME, split="validation", revision=PARQUET_REVISION))
    questions = [q for r in records for q in record_to_paper(r).questions]
    # Varied predictions: exact gold, another annotator's answer, special strings,
    # partial answers and answers to other questions.
    predictions = {}
    for i, q in enumerate(questions):
        gold = [a.answer_text for a in q.annotations]
        choice = i % 6
        if choice == 0:
            predictions[q.id] = gold[0]
        elif choice == 1:
            predictions[q.id] = gold[-1]
        elif choice == 2:
            predictions[q.id] = ("Yes", "No", "Unanswerable")[i % 3]
        elif choice == 3:
            predictions[q.id] = " ".join(gold[0].split()[: max(1, len(gold[0].split()) // 2)])
        elif choice == 4:
            predictions[q.id] = questions[(i + 1) % len(questions)].annotations[0].answer_text
        # choice == 5: no prediction
    spec = importlib.util.spec_from_file_location("official_qasper_evaluator", OFFICIAL)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    official_gold_answers = official.get_answers_and_evidence(official_gold(records), True)
    official_out = official.evaluate(
        official_gold_answers, {qid: {"answer": a, "evidence": []} for qid, a in predictions.items()}
    )

    answered = [q for q in questions if q.id in predictions]
    ours = evaluate_predictions(answered, predictions)
    expected_f1, expected_by_type = official_to_ours(official_out)
    # The official script counts missing predictions as 0 in the overall mean only.
    assert ours["answer_f1"] * len(answered) / len(questions) == pytest.approx(expected_f1, abs=1e-12)
    assert our_numbers(ours)[1] == pytest.approx(expected_by_type, abs=1e-12)
    assert official_out["Missing predictions"] == len(questions) - len(answered)
