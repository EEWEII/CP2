"""Level 2 (end-to-end) run from a YAML config (task 7.3, design D7, D8).

Usage::

    python experiments/run_e2e.py experiments/configs/level2/val_SEC+H_dense_B1000_n50.yaml
    python experiments/run_e2e.py CONFIG --set generation.concurrency=8 --set name=...

Each config gives one run directory under ``results/`` with ``config.yaml``,
``per_question.jsonl`` and ``summary.json``. LLM responses are cached in
``cache/llm/requests.sqlite``, so an interrupted run can simply be started again: answered
questions come from the cache and make no API calls. Several configs can be given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sarag.config import load_config, parse_overrides
from sarag.level1 import SUMMARY_FILENAME
from sarag.level2 import resolve_level2_config, run_level2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="dotted-key override, e.g. questions.limit=20")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    overrides = parse_overrides(args.overrides)
    configs = [load_config(path, overrides) for path in args.configs]
    for config in configs:  # refuse a bad config (e.g. tuning on test) before any work
        resolve_level2_config(config)
    papers_by_split: dict[str, list] = {}
    for config in configs:
        split = config["split"]
        if split not in papers_by_split:
            from sarag.qasper import load_split

            papers_by_split[split] = load_split(split)
        run_dir = run_level2(config, papers_by_split[split], results_root=args.results_root,
                             progress=True)
        summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
        by_type = " ".join(f"{t}={v['f1']:.4f}(n={v['n']})" for t, v in summary["by_type"].items())
        print(
            f"{run_dir.name}: {summary['n']} questions; Answer F1={summary['answer_f1']:.4f}; "
            f"{by_type}; Unanswerable share={summary['answer_kinds']['Unanswerable']['share']:.3f}; "
            f"API calls={summary['api_calls']}, failed={summary['counts']['failed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
