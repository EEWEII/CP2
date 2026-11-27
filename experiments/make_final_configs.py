"""Freeze the tuned chunking parameters into the final test configs (task 8.1, design D8).

Usage::

    python experiments/make_final_configs.py                 # reads results/tables/tuning_validation.json

Writes, under ``experiments/configs/final/``:

* ``level1/test_<S>_<method>_B<B>.yaml``: 5 strategies x {dense, bm25} x B in {500, 1000, 2000}
  (top-k cuts 1, 3, 5 come from the same runs);
* ``level2/test_<S>_dense_B1000.yaml`` for the 5 strategies, plus ``test_no-context.yaml``
  and ``test_oracle.yaml``.

Every config names its chunking parameters explicitly (no strategy defaults), so the
frozen files reference only the chosen values. Existing files are overwritten, which
must only happen before the test runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

STRATEGIES = ("F", "SEM", "P", "SEC", "SEC+H")
LEVEL1_METHODS = ("dense", "bm25")
LEVEL1_BUDGETS = (500, 1000, 2000)
LEVEL2_BUDGET = 1000
EVALUATION = {"tau": 0.5, "thresholds": [0.3, 0.5, 0.8], "min_match": 3}


def _params_text(params: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def _write(path: Path, header: list[str], config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(config, sort_keys=False, allow_unicode=True, default_flow_style=None)
    path.write_text("".join(f"# {line}\n" for line in header) + body, encoding="utf-8")


def build(tuning: dict[str, Any], out_dir: Path) -> list[Path]:
    chosen = tuning["chosen"]
    missing = [s for s in STRATEGIES if s not in chosen]
    if missing:
        raise SystemExit(f"Tuning result has no chosen values for {missing}")
    written = []
    for strategy in STRATEGIES:
        params = dict(chosen[strategy]["resolved_params"])
        source = chosen[strategy]["source"]
        header = [
            f"Frozen final config (task 8.1). `{strategy}` params: {_params_text(params)}",
            f"({source}; results/tables/tuning_validation.md). Do not edit after test runs.",
        ]
        for method in LEVEL1_METHODS:
            for budget in LEVEL1_BUDGETS:
                task = "8.2" if method == "dense" else "8.3"
                config = {
                    "name": f"l1-test-{strategy}-{method}-B{budget}",
                    "split": "test",
                    "tuning": False,
                    "chunking": {"strategy": strategy, "params": params},
                    "retrieval": {"method": method, "budget": budget, "top_k": [1, 3, 5]},
                    "evaluation": EVALUATION,
                }
                path = out_dir / "level1" / f"test_{strategy}_{method}_B{budget}.yaml"
                _write(path, [*header, f"Level 1 test matrix, task {task}."], config)
                written.append(path)
        config = {
            "name": f"l2-test-{strategy}-dense-B{LEVEL2_BUDGET}",
            "split": "test",
            "tuning": False,
            "chunking": {"strategy": strategy, "params": params},
            "retrieval": {"method": "dense", "budget": LEVEL2_BUDGET},
            "generation": {"mode": "retrieval", "prompt_version": 2, "concurrency": 8},
        }
        path = out_dir / "level2" / f"test_{strategy}_dense_B{LEVEL2_BUDGET}.yaml"
        _write(path, [*header, "Level 2 test run, task 8.4. Prompt frozen at version 2 (D6)."],
               config)
        written.append(path)
    for mode in ("no-context", "oracle"):
        config = {
            "name": f"l2-test-{mode}",
            "split": "test",
            "tuning": False,
            "generation": {"mode": mode, "prompt_version": 2, "concurrency": 8},
        }
        path = out_dir / "level2" / f"test_{mode}.yaml"
        _write(path, [f"Frozen final config: Level 2 {mode} reference point (task 8.4, design D7).",
                      "Prompt frozen at version 2 (D6). Do not edit after test runs."], config)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tuning", type=Path, default=Path("results/tables/tuning_validation.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/configs/final"))
    args = parser.parse_args(argv)
    tuning = json.loads(args.tuning.read_text(encoding="utf-8"))
    written = build(tuning, args.out_dir)
    print(f"Wrote {len(written)} configs under {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
