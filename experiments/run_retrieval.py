"""Level 1 retrieval run from a YAML config (task 5.3, design D8).

Usage::

    python experiments/run_retrieval.py experiments/configs/level1/val_SEC+H_dense_B1000.yaml
    python experiments/run_retrieval.py CONFIG --set retrieval.budget=500 --set name=...

Each config gives one run directory under ``results/`` with ``config.yaml``,
``per_question.jsonl`` and ``summary.json``. Several configs can be given at once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sarag.config import load_config, parse_overrides
from sarag.level1 import SUMMARY_FILENAME, run_level1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="dotted-key override, e.g. retrieval.budget=500")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    overrides = parse_overrides(args.overrides)
    papers_by_split: dict[str, list] = {}
    for path in args.configs:
        config = load_config(path, overrides)
        split = config.get("split")
        if split not in papers_by_split:
            from sarag.qasper import load_split

            papers_by_split[split] = load_split(split)
        run_dir = run_level1(config, papers_by_split[split], results_root=args.results_root,
                             progress=True)
        summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
        budget = summary["metrics"]["budget"]
        print(
            f"{run_dir.name}: evaluated {summary['counts']['evaluated']} questions; "
            f"Recall@B={budget['evidence_recall']:.4f} Any-Hit@B={budget['any_hit']:.4f} "
            f"MRR={budget['mrr']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
