"""Paired bootstrap comparison of two run directories (task 7.4, design D7).

Usage::

    python experiments/compare_runs.py results/<run_a> results/<run_b> --metric evidence_recall
    python experiments/compare_runs.py RUN_A RUN_B --metric f1          # Level 2 runs
    python experiments/compare_runs.py RUN_A RUN_B --metric any_hit --cut top_3 --tau 0.8

Prints the mean of each run, the mean difference (a - b) and its confidence interval
as JSON. Both runs must cover the same questions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sarag.stats import DEFAULT_CONFIDENCE, DEFAULT_RESAMPLES, DEFAULT_SEED, compare_runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--metric", required=True,
                        help="evidence_recall, any_hit or mrr (Level 1); f1 (Level 2)")
    parser.add_argument("--cut", default="budget", help="Level 1 cut: budget or top_<k>")
    parser.add_argument("--tau", type=float, default=None,
                        help="Level 1 coverage threshold (default: the run's own)")
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    result = compare_runs(args.run_a, args.run_b, args.metric, cut=args.cut, tau=args.tau,
                          n_resamples=args.resamples, confidence=args.confidence, seed=args.seed)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
