"""Recompute Level 1 metrics of completed runs at other coverage thresholds (task 5.4).

Usage::

    python experiments/threshold_sensitivity.py results/<run_id> [more run dirs] --tau 0.3 0.5 0.8

Metrics are recomputed from the matching blocks stored in ``per_question.jsonl``;
nothing is chunked, embedded or retrieved. Writes
``threshold_sensitivity.json`` into each run directory and prints a table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sarag.evaluation import DEFAULT_THRESHOLDS, metrics_at
from sarag.level1 import load_records

OUTPUT_FILENAME = "threshold_sensitivity.json"


def sensitivity(run_dir: Path, taus: list[float]) -> dict[str, dict[str, dict[str, float]]]:
    records = load_records(run_dir)
    return {str(tau): metrics_at(records, tau) for tau in taus}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--tau", nargs="+", type=float, default=list(DEFAULT_THRESHOLDS))
    args = parser.parse_args(argv)
    for run_dir in args.runs:
        result = sensitivity(run_dir, args.tau)
        (run_dir / OUTPUT_FILENAME).write_text(
            json.dumps({"run_id": run_dir.name, "thresholds": result}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"{run_dir.name}")
        for tau, cuts in result.items():
            b = cuts.get("budget", {})
            print(f"  tau={tau}: Recall@B={b.get('evidence_recall', 0):.4f} "
                  f"Any-Hit@B={b.get('any_hit', 0):.4f} MRR={b.get('mrr', 0):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
