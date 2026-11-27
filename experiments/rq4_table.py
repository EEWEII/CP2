"""RQ4 summary table from the six parser-robustness runs (task 9.4, design D10).

Usage::

    python experiments/rq4_table.py                 # latest run of each RQ4 config
    python experiments/rq4_table.py RUN_DIR [RUN_DIR ...]

Reads only saved run records (no retrieval). Two views:

* **Per run**: Level 1 metrics with recall normalised by the evidence locatable in
  that run's documents, plus unlocatable-evidence counts and rates.
* **Common evidence**: metrics recomputed over the evidence entries that are
  locatable in *every* source, for the questions evaluated in every run. Each
  source then answers the same questions over the same evidence, so differences
  between sources come from structure and chunking, not from what the parser lost.

Writes ``results/tables/rq4_level1.json`` and ``.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sarag.evaluation import question_metrics
from sarag.level1 import SUMMARY_FILENAME, load_records

SOURCES = ("qasper", "pdf-parser", "plaintext")
STRATEGIES = ("F", "SEC+H")
METRICS = ("evidence_recall", "any_hit", "mrr")


def latest_runs(results_root: Path) -> list[Path]:
    runs = []
    for source in SOURCES:
        for strategy in STRATEGIES:
            name = f"rq4-test-{source}-{strategy}-dense-B1000"
            found = sorted(d for d in results_root.glob(f"*_{name}_*")
                           if (d / SUMMARY_FILENAME).is_file())
            if not found:
                raise SystemExit(f"No completed run for {name} under {results_root}")
            runs.append(found[-1])
    return runs


def common_evidence(runs: dict[tuple[str, str], list[dict]]) -> dict[tuple[str, str], set[str]]:
    """(question id, annotation id) -> evidence entries kept in every run."""
    common: dict[tuple[str, str], set[str]] | None = None
    for records in runs.values():
        kept = {(r["question_id"], a["annotation_id"]): set(a["evidence"])
                for r in records if r["exclusion"] is None for a in r["annotators"]}
        if common is None:
            common = kept
        else:
            common = {k: v & kept[k] for k, v in common.items() if k in kept}
    return {k: v for k, v in (common or {}).items() if v}


def common_metrics(records: list[dict], common: dict, tau: float) -> tuple[dict, int]:
    sums, n = dict.fromkeys(METRICS, 0.0), 0
    for r in records:
        if r["exclusion"] is not None:
            continue
        annotators = []
        for a in r["annotators"]:
            keep = common.get((r["question_id"], a["annotation_id"]), set())
            entries = [s for e, s in zip(a["evidence"], a["budget"], strict=True) if e in keep]
            if entries:
                annotators.append(entries)
        if not annotators:
            continue
        n += 1
        for name, value in question_metrics(annotators, tau).items():
            sums[name] += value
    return ({k: v / n for k, v in sums.items()} if n else {}), n


def build_report(run_dirs: list[Path]) -> tuple[dict, list[str]]:
    """The RQ4 report (JSON-ready) and its Markdown lines, from saved run records only."""
    summaries, records = {}, {}
    for run_dir in run_dirs:
        summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
        key = (summary.get("documents", {}).get("source", "qasper"), summary["strategy"])
        summaries[key], records[key] = summary, load_records(run_dir)
    tau = next(iter(summaries.values()))["tau"]
    common = common_evidence(records)

    rows = []
    for key in sorted(summaries, key=lambda k: (SOURCES.index(k[0]), STRATEGIES.index(k[1]))):
        s = summaries[key]
        loc = s["locatability"]
        cm, n_common = common_metrics(records[key], common, tau)
        rows.append({
            "source": key[0], "strategy": key[1], "run_id": s["run_id"],
            "parser": s.get("documents", {}).get("parser"),
            "papers": s["counts"]["papers"], "questions": s["counts"]["questions"],
            "evaluated": s["counts"]["evaluated"],
            "excluded": s["counts"]["excluded"],
            "chunks": s["chunks"],
            "locatability": loc,
            "metrics": s["metrics"]["budget"],
            "common_evidence": {"questions": n_common, **cm},
        })
    report = {"tau": tau, "common_evidence_entries": sum(len(v) for v in common.values()),
              "rows": rows}

    lines = [
        "# RQ4: parser robustness (Level 1, test subset, dense, B = 1000)",
        "",
        f"Coverage threshold tau = {tau}. Recall is normalised by the evidence locatable in each "
        "run's documents (design D10). Source runs: see `rq4_level1.json`.",
        "",
        "| Source | Strategy | Papers | Evaluated | Unlocatable entries | Unlocatable rate "
        "| Excluded (unlocatable) | Chunks (mean tokens) | Recall@1000 | Any-Hit@1000 | MRR |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        loc, m = r["locatability"], r["metrics"]
        lines.append(
            f"| {r['source']} | `{r['strategy']}` | {r['papers']} | {r['evaluated']} "
            f"| {loc['unlocatable_entries']} / {loc['evidence_entries']} "
            f"| {loc['unlocatable_rate']:.3f} | {loc['questions_excluded_unlocatable']} "
            f"| {r['chunks']['total']} ({r['chunks']['mean_tokens']:.0f}) "
            f"| {m['evidence_recall']:.3f} | {m['any_hit']:.3f} | {m['mrr']:.3f} |"
        )
    lines += [
        "",
        f"**Common evidence.** Only evidence locatable in all three sources "
        f"({report['common_evidence_entries']} annotator entries), on the questions evaluated "
        "in every run:",
        "",
        "| Source | Strategy | Questions | Recall@1000 | Any-Hit@1000 | MRR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        c = r["common_evidence"]
        lines.append(f"| {r['source']} | `{r['strategy']}` | {c['questions']} "
                     f"| {c['evidence_recall']:.3f} | {c['any_hit']:.3f} | {c['mrr']:.3f} |")
    lines += ["", "Runs:", ""] + [f"- {r['source']} / `{r['strategy']}`: `{r['run_id']}`"
                                  for r in rows]
    return report, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/tables/rq4_level1"))
    args = parser.parse_args(argv)

    report, lines = build_report(args.runs or latest_runs(args.results_root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
