"""Paired bootstrap comparison (task 7.4)."""

import json

import pytest
import yaml

from sarag.stats import ComparisonError, compare_runs, paired_bootstrap, run_values


def values(xs, prefix="q"):
    return {f"{prefix}{i}": float(x) for i, x in enumerate(xs)}


def test_identical_runs_give_zero_difference_and_a_ci_containing_zero():
    a = values([0.0, 0.5, 1.0, 1.0, 0.25, 0.0, 0.8])
    result = paired_bootstrap(a, dict(a))
    assert result.mean_diff == 0.0
    assert result.ci_low <= 0.0 <= result.ci_high
    assert (result.ci_low, result.ci_high) == (0.0, 0.0)
    assert not result.significant
    assert result.n == 7 and result.n_resamples == 1000 and result.confidence == 0.95


def test_a_clear_improvement_is_significant():
    a = values([1.0] * 40 + [0.0] * 10)
    b = values([0.0] * 40 + [1.0] * 10)
    result = paired_bootstrap(a, b)
    assert result.mean_diff == pytest.approx(0.6)
    assert 0 < result.ci_low < 0.6 < result.ci_high
    assert result.significant


def test_ci_contains_the_observed_difference_and_is_deterministic():
    a = values([0.2, 0.9, 0.4, 0.7, 0.1, 0.6, 0.3, 0.8])
    b = values([0.3, 0.6, 0.4, 0.5, 0.2, 0.6, 0.1, 0.7])
    first = paired_bootstrap(a, b, n_resamples=500, seed=7)
    assert first.ci_low <= first.mean_diff <= first.ci_high
    assert first == paired_bootstrap(dict(reversed(list(a.items()))), b, n_resamples=500, seed=7)
    swapped = paired_bootstrap(b, a, n_resamples=500, seed=7)
    assert swapped.mean_diff == pytest.approx(-first.mean_diff)
    assert (swapped.ci_low, swapped.ci_high) == pytest.approx((-first.ci_high, -first.ci_low))


def test_pairing_removes_shared_question_difficulty():
    # Both runs vary a lot across questions, but a is always exactly 0.1 better.
    b = values([0.0, 0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6])
    a = {k: v + 0.1 for k, v in b.items()}
    result = paired_bootstrap(a, b)
    assert result.ci_low == pytest.approx(0.1) and result.ci_high == pytest.approx(0.1)


def test_different_question_sets_are_refused():
    with pytest.raises(ComparisonError, match="different questions"):
        paired_bootstrap(values([1, 0]), values([1, 0, 1]))
    with pytest.raises(ComparisonError):
        paired_bootstrap({}, {})
    with pytest.raises(ComparisonError):
        paired_bootstrap(values([1]), values([1]), n_resamples=0)


def write_run(path, level, records):
    path.mkdir(parents=True)
    (path / "config.yaml").write_text(yaml.safe_dump({"level": level}), encoding="utf-8")
    with (path / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def test_compare_level2_runs_from_run_directories(tmp_path):
    a = write_run(tmp_path / "a", 2, [{"question_id": "q1", "f1": 1.0},
                                      {"question_id": "q2", "f1": 0.5}])
    b = write_run(tmp_path / "b", 2, [{"question_id": "q2", "f1": 0.5},
                                      {"question_id": "q1", "f1": 0.0}])
    result = compare_runs(a, b, "f1")
    assert result["mean_diff"] == pytest.approx(0.5)
    assert result["run_a"] == "a" and result["metric"] == "f1"
    assert compare_runs(a, a, "f1")["mean_diff"] == 0.0
    with pytest.raises(ComparisonError, match="Level 2 metric"):
        run_values(a, "mrr")


def test_level1_values_skip_excluded_questions_and_can_use_another_tau(tmp_path, counter):
    from conftest import hashing_embedder
    from sarag.cache import EmbeddingCache
    from sarag.level1 import run_level1
    from test_evaluation import l1_config, synthetic_paper

    run_dir = run_level1(l1_config(), [synthetic_paper("p1")], results_root=tmp_path / "results",
                         embedder=hashing_embedder,
                         cache=EmbeddingCache(tmp_path / "emb", model_id="hashing"),
                         counter=counter)
    recall = run_values(run_dir, "evidence_recall")
    assert set(recall) == {"p1-q1", "p1-q6"}  # the other four questions are excluded
    strict = run_values(run_dir, "evidence_recall", tau=1.0)
    assert all(strict[q] <= recall[q] for q in recall)
    assert set(run_values(run_dir, "any_hit", cut="top_3")) == set(recall)
    result = compare_runs(run_dir, run_dir, "evidence_recall")
    assert result["mean_diff"] == 0.0 and result["ci_low"] <= 0.0 <= result["ci_high"]
    with pytest.raises(ComparisonError, match="no cut"):
        run_values(run_dir, "mrr", cut="top_10")
