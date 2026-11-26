"""Paired bootstrap comparison of two runs (design D7, qasper-evaluation spec, task 7.4).

Two runs are compared on the same questions. Each bootstrap resample draws
questions with replacement (one draw shared by both runs, which keeps them
paired) and records the mean per-question difference ``a - b``. The confidence
interval is the percentile interval of those resampled means.

Per-question values come from saved run records only (:func:`run_values`):

* Level 1: ``evidence_recall``, ``any_hit`` or ``mrr`` of a cut (``budget`` or
  ``top_<k>``), at the run's ``tau`` or at another threshold (recomputed from the
  stored matching blocks). Excluded questions have no value.
* Level 2: ``f1`` (Answer F1 of every question).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sarag.config import CONFIG_FILENAME
from sarag.evaluation import METRIC_NAMES, record_metrics
from sarag.level1 import PER_QUESTION_FILENAME

DEFAULT_RESAMPLES = 1000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_SEED = 0
LEVEL2_METRICS = ("f1",)


class ComparisonError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    n: int
    """Number of paired questions."""
    mean_a: float
    mean_b: float
    mean_diff: float
    """Observed mean of ``a - b`` over the questions."""
    ci_low: float
    ci_high: float
    confidence: float
    n_resamples: int
    seed: int

    @property
    def significant(self) -> bool:
        """True when the confidence interval excludes 0."""
        return self.ci_low > 0 or self.ci_high < 0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "significant": self.significant}


def paired_bootstrap(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> BootstrapResult:
    """Paired bootstrap of ``mean(a - b)`` over questions (``a`` and ``b``: question id -> value).

    Both runs must cover exactly the same questions.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ComparisonError(f"n_resamples must be a positive integer, got {n_resamples!r}")
    if not 0 < confidence < 1:
        raise ComparisonError(f"confidence must be in (0, 1), got {confidence!r}")
    if set(a) != set(b):
        only_a, only_b = len(set(a) - set(b)), len(set(b) - set(a))
        raise ComparisonError(
            f"The runs cover different questions ({only_a} only in a, {only_b} only in b)"
        )
    if not a:
        raise ComparisonError("No questions to compare")
    ids = sorted(a)  # fixed order, so the result does not depend on dict order
    va = np.array([a[i] for i in ids], dtype=np.float64)
    vb = np.array([b[i] for i in ids], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(seed)
    resampled = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, 100):  # chunks keep memory small for large n
        stop = min(n_resamples, start + 100)
        idx = rng.integers(0, len(ids), size=(stop - start, len(ids)))
        resampled[start:stop] = diff[idx].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(resampled, [alpha, 1 - alpha])
    return BootstrapResult(
        n=len(ids),
        mean_a=float(va.mean()),
        mean_b=float(vb.mean()),
        mean_diff=float(diff.mean()),
        ci_low=float(low),
        ci_high=float(high),
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
    )


def _run_level(run_dir: Path) -> int:
    import yaml

    with (run_dir / CONFIG_FILENAME).open(encoding="utf-8") as f:
        return int(yaml.safe_load(f).get("level", 1))


def run_values(
    run_dir: str | Path, metric: str, *, cut: str = "budget", tau: float | None = None
) -> dict[str, float]:
    """Per-question values of ``metric`` from a run directory (question id -> value)."""
    run_dir = Path(run_dir)
    level = _run_level(run_dir)
    with (run_dir / PER_QUESTION_FILENAME).open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if level == 2:
        if metric not in LEVEL2_METRICS:
            raise ComparisonError(f"Level 2 metric must be one of {LEVEL2_METRICS}, got {metric!r}")
        return {r["question_id"]: float(r[metric]) for r in records}
    if metric not in METRIC_NAMES:
        raise ComparisonError(f"Level 1 metric must be one of {METRIC_NAMES}, got {metric!r}")
    values = {}
    for r in records:
        if r["exclusion"] is not None:
            continue
        cuts = r["metrics"] if tau is None else record_metrics(r, tau)
        if cut not in cuts:
            raise ComparisonError(f"Run {run_dir.name} has no cut {cut!r}; it has {sorted(cuts)}")
        values[r["question_id"]] = float(cuts[cut][metric])
    return values


def compare_runs(
    run_a: str | Path,
    run_b: str | Path,
    metric: str,
    *,
    cut: str = "budget",
    tau: float | None = None,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Paired bootstrap of ``metric`` between two run directories (``a - b``)."""
    a = run_values(run_a, metric, cut=cut, tau=tau)
    b = run_values(run_b, metric, cut=cut, tau=tau)
    result = paired_bootstrap(a, b, n_resamples=n_resamples, confidence=confidence, seed=seed)
    return {"run_a": Path(run_a).name, "run_b": Path(run_b).name, "metric": metric,
            "cut": cut, "tau": tau, **result.to_dict()}
