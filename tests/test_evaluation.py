"""Group 5: Level 1 retrieval evaluation (qasper-evaluation spec, design D5/D8)."""

import json
import sys
from pathlib import Path

import pytest

from conftest import hashing_embedder
from sarag.config import ConfigError
from sarag.document import Document
from sarag.evaluation import (
    annotator_metrics,
    covered_fraction,
    evidence_coverage,
    is_heading_evidence,
    matching_blocks,
    metrics_at,
    normalise_tokens,
    question_metrics,
    score_evidence,
    section_heading_names,
    select_evidence,
)
from sarag.level1 import load_records, resolve_level1_config, run_level1
from sarag.qasper import Annotation, AnswerType, QasperPaper, Question

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import threshold_sensitivity  # noqa: E402

WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()


def words(n, offset=0):
    """``n`` distinct words (cycling through two alphabets so they never repeat early)."""
    return [f"{WORDS[i % 10]}{i // 10}" for i in range(offset, offset + n)]


def annotation(evidence=(), kind=AnswerType.EXTRACTIVE, aid="a1"):
    return Annotation(
        annotation_id=aid,
        answer_type=kind,
        extractive_spans=("x",) if kind is AnswerType.EXTRACTIVE else (),
        free_form_answer="",
        yes_no=None,
        evidence=tuple(evidence),
        highlighted_evidence=(),
    )


def question(*annotations, qid="q1", paper="paper", text="What is studied?"):
    return Question(qid, paper, text, tuple(annotations))


# --- 5.1: coverage --------------------------------------------------------------


def test_normalisation_lowercases_and_drops_whitespace_and_punctuation():
    assert normalise_tokens("  The  BERT-base\nmodel, (v2).") == ["the", "bert", "base", "model", "v2"]


def test_verbatim_evidence_has_coverage_one():
    evidence = "We evaluate on the SQuAD and TriviaQA datasets, reporting exact match."
    chunk = "Intro text here. " + evidence + " More text follows after it."
    assert evidence_coverage(evidence, [chunk]) == 1.0


def test_evidence_split_across_chunks_adds_up():
    evidence = " ".join(words(20))
    first = "start " + " ".join(words(8)) + " end"  # 40%
    second = "other " + " ".join(words(6, offset=8)) + " text"  # next 30%
    unrelated = " ".join(words(20, offset=50))
    assert evidence_coverage(evidence, [first]) == pytest.approx(0.4)
    assert evidence_coverage(evidence, [second]) == pytest.approx(0.3)
    assert evidence_coverage(evidence, [first, second, unrelated]) == pytest.approx(0.7)


def test_overlapping_chunks_are_not_double_counted():
    evidence = " ".join(words(10))
    a, b = " ".join(words(6)), " ".join(words(6, offset=2))
    assert evidence_coverage(evidence, [a, b]) == pytest.approx(0.8)


def test_matching_is_in_order():
    evidence = words(9)
    shuffled = evidence[6:] + evidence[3:6] + evidence[:3]  # three 3-word blocks, reversed
    blocks = matching_blocks(evidence, shuffled, min_match=3)
    assert covered_fraction(9, [blocks]) == pytest.approx(3 / 9)


def test_short_scattered_matches_are_ignored():
    evidence = "the model of the task and the data of the paper".split()
    unrelated = "the cat of the house and the dog of the garden".split()
    assert covered_fraction(len(evidence), [matching_blocks(evidence, unrelated, 1)]) > 0.5
    assert matching_blocks(evidence, unrelated, min_match=3) == []


def test_empty_evidence_or_content():
    assert evidence_coverage("", ["some text"]) == 0.0
    assert evidence_coverage("some text here", []) == 0.0


# --- 5.2: evidence selection, exclusions, metrics -----------------------------------


@pytest.fixture
def doc():
    return Document.build(
        id="paper",
        title="A Paper",
        sections=[
            ("Abstract", ["Abstract text."]),
            ("Experiments", ["Exp text."]),
            ("Experiments ::: Results", ["Results text."]),
        ],
    )


def test_section_heading_names_include_last_nested_part(doc):
    assert section_heading_names(doc) == {"Abstract", "Experiments", "Experiments ::: Results",
                                          "Results"}


@pytest.mark.parametrize(
    "entry, expected",
    [
        ("Experiments ::: Results", True),
        ("Results", True),
        ("  Results:  ", True),
        ("Experiments:", True),
        ("Results text.", False),
        ("Related Work", False),
        ("", False),
    ],
)
def test_is_heading_evidence(entry, expected, doc):
    assert is_heading_evidence(entry, section_heading_names(doc)) is expected


def test_heading_evidence_is_removed_and_counted(doc):
    q = question(annotation(["Experiments ::: Results", "Results text."]))
    selected = select_evidence(q, doc)
    assert selected.exclusion is None
    assert selected.annotators[0].evidence == ("Results text.",)
    assert selected.removed_headings == 1 and selected.annotators[0].removed_headings == 1


def test_unanswerable_question_is_excluded(doc):
    q = question(annotation(kind=AnswerType.UNANSWERABLE), annotation(kind=AnswerType.UNANSWERABLE, aid="a2"))
    assert select_evidence(q, doc).exclusion == "unanswerable"


def test_mixed_unanswerable_uses_the_answering_annotator(doc):
    q = question(annotation(kind=AnswerType.UNANSWERABLE), annotation(["Exp text."], aid="a2"))
    selected = select_evidence(q, doc)
    assert selected.exclusion is None
    assert [a.annotation_id for a in selected.annotators] == ["a2"]


def test_figure_table_only_question_is_excluded(doc):
    q = question(annotation(["FLOAT SELECTED: Table 1: Results"]))
    assert select_evidence(q, doc).exclusion == "figure_table_only"


def test_heading_only_question_is_excluded(doc):
    q = question(
        annotation(["Experiments ::: Results", "FLOAT SELECTED: Table 2"]),
        annotation(["Results"], aid="a2"),
    )
    selected = select_evidence(q, doc)
    assert selected.exclusion == "heading_only" and selected.removed_headings == 2


def test_question_without_any_evidence_is_excluded(doc):
    q = question(annotation([]), annotation([], kind=AnswerType.YES_NO, aid="a2"))
    assert select_evidence(q, doc).exclusion == "no_evidence"


def test_annotator_without_usable_evidence_is_left_out_of_the_maximum(doc):
    q = question(annotation(["FLOAT SELECTED: Figure 1"]), annotation(["Exp text."], aid="a2"))
    assert [a.annotation_id for a in select_evidence(q, doc).annotators] == ["a2"]


def test_multiple_annotators_take_the_maximum():
    e1, e2, e3 = (" ".join(words(10, offset=o)) for o in (0, 20, 40))
    contents = [e1, e3]
    first = score_evidence([e1, e2], contents)  # recall 0.5
    second = score_evidence([e3], contents)  # recall 1.0
    assert annotator_metrics(first, 0.5)["evidence_recall"] == 0.5
    assert annotator_metrics(second, 0.5)["evidence_recall"] == 1.0
    assert question_metrics([first, second], 0.5)["evidence_recall"] == 1.0


def test_any_hit_and_mrr():
    e = " ".join(words(10))
    half = " ".join(words(5))
    other = " ".join(words(10, offset=30))
    scored = score_evidence([e], [other, half, e[: len(e) // 2], e])
    # Chunks 2 and 3 together cover > 0.5, but only chunk 4 alone covers e at tau 0.8.
    m = annotator_metrics(scored, 0.8)
    assert m == {"evidence_recall": 1.0, "any_hit": 1.0, "mrr": 0.25}
    m = annotator_metrics(scored, 0.5)
    assert m["mrr"] == 0.5
    assert annotator_metrics(score_evidence([e], [other]), 0.5) == {
        "evidence_recall": 0.0, "any_hit": 0.0, "mrr": 0.0
    }


def test_mrr_uses_the_first_rank_over_all_evidence():
    e1, e2 = " ".join(words(10)), " ".join(words(10, offset=20))
    scored = score_evidence([e1, e2], [" ".join(words(4, offset=40)), e2, e1])
    assert annotator_metrics(scored, 0.5)["mrr"] == 0.5


def test_top_k_metrics_use_only_the_first_k_chunks():
    e = " ".join(words(10))
    scored = score_evidence([e], [" ".join(words(10, offset=30)), e])
    assert annotator_metrics(scored, 0.5, n_chunks=1)["evidence_recall"] == 0.0
    assert annotator_metrics(scored, 0.5, n_chunks=2)["evidence_recall"] == 1.0


# --- 5.3: Level 1 runs ------------------------------------------------------------

EVIDENCE_A = "We collect ten thousand questions from crowd workers on Mechanical Turk."
EVIDENCE_B = "The model is trained with Adam and a learning rate of one in a thousand."


def synthetic_paper(pid="p1", title="Crowd QA"):
    doc = Document.build(
        id=pid,
        title=title,
        sections=[
            ("Abstract", ["We present a crowd sourced question answering dataset."]),
            ("Data Collection", [EVIDENCE_A, "Workers were paid fairly for every question."]),
            ("Training", [EVIDENCE_B, "Training takes two hours on one GPU."]),
            ("Experimental Setup", ["We compare against three strong baselines."]),
        ],
    )
    qs = (
        question(annotation([EVIDENCE_A]), annotation([EVIDENCE_A, EVIDENCE_B], aid="a2"),
                 qid=f"{pid}-q1", paper=pid, text="Who collected the questions?"),
        question(annotation(kind=AnswerType.UNANSWERABLE), qid=f"{pid}-q2", paper=pid),
        question(annotation(["Training", "FLOAT SELECTED: Table 1"]), qid=f"{pid}-q3", paper=pid),
        question(annotation(["FLOAT SELECTED: Table 2"]), qid=f"{pid}-q4", paper=pid),
        question(annotation([]), qid=f"{pid}-q5", paper=pid),
        question(annotation(["Training", EVIDENCE_B]), qid=f"{pid}-q6", paper=pid,
                 text="What optimizer and learning rate are used?"),
    )
    return QasperPaper(doc, qs)


def l1_config(strategy="SEC+H", **overrides):
    config = {
        "name": f"test-{strategy}",
        "split": "validation",
        "chunking": {"strategy": strategy, "params": {"target": 64} if strategy.startswith("SEC") else {}},
        "retrieval": {"method": "dense", "budget": 40, "top_k": [1, 3]},
    }
    config.update(overrides)
    return config


def run(tmp_path, counter, config=None, papers=None):
    from sarag.cache import EmbeddingCache

    return run_level1(
        config or l1_config(),
        papers or [synthetic_paper("p1"), synthetic_paper("p2", "Other QA")],
        results_root=tmp_path / "results",
        embedder=hashing_embedder,
        cache=EmbeddingCache(tmp_path / "emb", model_id="hashing"),
        counter=counter,
    )


def test_level1_run_writes_config_records_and_summary(tmp_path, counter):
    run_dir = run(tmp_path, counter)
    assert {p.name for p in run_dir.iterdir()} == {"config.yaml", "per_question.jsonl", "summary.json"}
    records = load_records(run_dir)
    assert len(records) == 12
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["evaluated"] == 4
    assert summary["counts"]["excluded"] == {
        "unanswerable": 2, "no_evidence": 2, "figure_table_only": 2, "heading_only": 2
    }
    assert summary["counts"]["removed_heading_evidence"] == 4
    assert summary["counts"]["questions_with_removed_heading_evidence"] == 4
    assert set(summary["metrics"]) == {"budget", "top_1", "top_3"}
    assert set(summary["threshold_sensitivity"]) == {"0.3", "0.5", "0.8"}
    assert summary["threshold_sensitivity"]["0.5"] == summary["metrics"]
    assert summary["mean_retrieved_tokens"] <= 40


def test_level1_records_hold_retrieved_chunks_and_blocks(tmp_path, counter):
    records = load_records(run(tmp_path, counter))
    evaluated = [r for r in records if r["exclusion"] is None]
    for r in evaluated:
        assert sum(c["n_tokens"] for c in r["retrieved"]["budget"]) == r["retrieved_tokens"] <= 40
        assert len(r["retrieved"]["top_k"]) == 3
        assert all(c["chunk_id"].startswith(r["paper_id"] + "#") for c in r["retrieved"]["budget"])
        for a in r["annotators"]:
            assert len(a["budget"]) == len(a["evidence"])
            assert all(len(e["blocks"]) == len(r["retrieved"]["budget"]) for e in a["budget"])
    q1 = next(r for r in evaluated if r["question_id"] == "p1-q1")
    assert [a["annotation_id"] for a in q1["annotators"]] == ["a1", "a2"]
    q6 = next(r for r in evaluated if r["question_id"] == "p1-q6")
    assert q6["annotators"][0]["evidence"] == [EVIDENCE_B] and q6["removed_heading_evidence"] == 1


def test_heading_prefix_does_not_count_as_coverage(tmp_path, counter):
    """Evidence that only matches the SEC+H prefix ("<title> > <section>") gets no coverage."""
    from sarag.chunking import chunk_document

    doc = Document.build(
        id="zp",
        title="Zebra Lexicon",
        sections=[("Annotation Protocol", ["Workers labelled each item twice."])],
    )
    evidence = "Zebra Lexicon Annotation Protocol"  # the prefix words; not a heading entry
    (chunk,) = chunk_document(doc, "SEC+H", {"target": 64}, counter=counter)
    assert chunk.prefix == "Zebra Lexicon > Annotation Protocol"
    assert evidence_coverage(evidence, [chunk.embed_text], min_match=1) == 1.0
    assert evidence_coverage(evidence, [chunk.text], min_match=1) == 0.0

    q = question(annotation([evidence]), qid="zp-q", paper="zp", text="Zebra lexicon protocol")
    config = l1_config(evaluation={"min_match": 1})
    (record,) = load_records(run(tmp_path, counter, config, [QasperPaper(doc, (q,))]))
    assert record["exclusion"] is None
    assert [c["chunk_id"] for c in record["retrieved"]["budget"]] == [chunk.id]
    entry = record["annotators"][0]["budget"][0]
    assert entry["blocks"] == [[]]
    assert record["metrics"]["budget"]["evidence_recall"] == 0.0


@pytest.mark.parametrize("strategy", ["F", "P", "SEC", "SEM"])
def test_level1_runs_for_other_strategies_and_bm25(strategy, tmp_path, counter):
    config = l1_config(strategy, retrieval={"method": "bm25", "budget": 60, "top_k": [1]})
    summary = json.loads((run(tmp_path, counter, config) / "summary.json").read_text(encoding="utf-8"))
    assert summary["method"] == "bm25" and summary["counts"]["evaluated"] == 4
    assert "embedding_cache" not in summary


def test_resolved_config_fills_defaults(counter):
    cfg = resolve_level1_config(l1_config("F"))
    assert cfg["chunking"]["params"] == {"size": 256, "overlap": 50}
    assert cfg["evaluation"] == {"tau": 0.5, "thresholds": [0.3, 0.5, 0.8], "min_match": 3}
    assert cfg["retrieval"]["embedding_model"].startswith("BAAI/bge-base-en-v1.5@")
    assert cfg["data"]["dataset"] == "allenai/qasper"


def test_tuning_on_test_is_refused():
    with pytest.raises(ConfigError, match="only allowed on the validation split"):
        resolve_level1_config(l1_config(split="test", tuning=True))
    resolve_level1_config(l1_config(split="test"))  # a non-tuning test run is fine


@pytest.mark.parametrize(
    "change",
    [
        {"split": "dev"},
        {"retrieval": {"method": "splade", "budget": 10}},
        {"retrieval": {"method": "dense"}},
        {"retrieval": {"method": "dense", "budget": 10, "top_k": [0]}},
        {"chunking": {"strategy": "XYZ"}},
        {"evaluation": {"tau": 1.5}},
        {"evaluation": {"min_match": 0}},
        {"unexpected": 1},
    ],
)
def test_invalid_level1_configs_are_rejected(change):
    with pytest.raises(ConfigError):
        resolve_level1_config(l1_config(**change))


# --- 5.4: threshold sensitivity from saved records ---------------------------------


def test_threshold_sensitivity_needs_no_retrieval(tmp_path, counter, monkeypatch):
    run_dir = run(tmp_path, counter)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    def forbidden(*args, **kwargs):
        raise AssertionError("retrieval or chunking was called")

    import sarag.chunking
    import sarag.retrieval

    for cls in (sarag.retrieval.DenseRetriever, sarag.retrieval.BM25Retriever):
        monkeypatch.setattr(cls, "index", forbidden)
    for cls in (sarag.retrieval.DenseIndex, sarag.retrieval.BM25Index):
        monkeypatch.setattr(cls, "rank", forbidden)
    monkeypatch.setattr(sarag.chunking, "chunk_document", forbidden)

    result = threshold_sensitivity.sensitivity(run_dir, [0.5, 0.8])
    assert result["0.5"] == summary["metrics"]
    assert result["0.8"] == summary["threshold_sensitivity"]["0.8"]
    assert threshold_sensitivity.main([str(run_dir), "--tau", "0.8"]) == 0
    saved = json.loads((run_dir / "threshold_sensitivity.json").read_text(encoding="utf-8"))
    assert saved["thresholds"]["0.8"] == result["0.8"]


def test_metrics_are_monotone_in_tau(tmp_path, counter):
    records = load_records(run(tmp_path, counter))
    low, mid, high = (metrics_at(records, t)["budget"] for t in (0.3, 0.5, 0.8))
    for name in ("evidence_recall", "any_hit", "mrr"):
        assert low[name] >= mid[name] >= high[name]
