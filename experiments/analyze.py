"""Thesis result tables, significance tests and plots from saved run directories (tasks 11.1-11.3).

Usage::

    python experiments/analyze.py
    python experiments/analyze.py --results-root results --out results/tables --figures results/figures

Every number comes from files in run directories (``summary.json``,
``per_question.jsonl``); nothing is chunked, embedded, retrieved or generated.
The runs are found by the ``name`` of each frozen config in
``experiments/configs/final/`` (and ``experiments/configs/rq4/``): for each name,
the latest run directory with a ``summary.json`` is used. Every table lists the
run ids it was built from, and ``analysis_sources.json`` collects them all.

Outputs (Markdown for the thesis, JSON with the same numbers):

* ``level1_test``: Level 1 test matrix (dense and BM25, B in {500, 1000, 2000},
  top-k cuts from the B = 1000 runs).
* ``level2_test``: Level 2 test runs (overall and per-type Answer F1, no-context,
  oracle).
* ``answer_types_test``: per-answer-type analysis (task 11.3): per-type F1 relative
  to ``F``, abstention on answerable questions, and Answer F1 split by whether the
  Level 1 run with the same retrieval found evidence.
* ``threshold_sensitivity_test``: Level 1 metrics recomputed at tau in {0.3, 0.5, 0.8}.
* ``rq4_level1``: the RQ4 table (``experiments/rq4_table.py``).
* ``significance_test``: paired bootstrap for the key pairs (task 11.2).
* Figures (PNG): recall vs budget, F1 by answer type, threshold sensitivity, RQ4.

The output is deterministic: rerunning over the same run directories rewrites
byte-identical files (no timestamps; fixed bootstrap seed; PNG metadata without
a software version).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from rq4_table import build_report as build_rq4_report
from sarag.evaluation import metrics_at
from sarag.level1 import PER_QUESTION_FILENAME, SUMMARY_FILENAME, load_records
from sarag.stats import DEFAULT_RESAMPLES, DEFAULT_SEED, compare_runs

STRATEGIES = ("F", "SEM", "P", "SEC", "SEC+H")
METHODS = ("dense", "bm25")
BUDGETS = (500, 1000, 2000)
TOP_K = (1, 3, 5)
TAUS = (0.3, 0.5, 0.8)
ANSWER_TYPES = ("extractive", "abstractive", "yes_no", "unanswerable")
TYPE_LABELS = {"extractive": "Extractive", "abstractive": "Abstractive",
               "yes_no": "Yes/no", "unanswerable": "Unanswerable"}
L1_METRICS = ("evidence_recall", "any_hit", "mrr")
METRIC_LABELS = {"evidence_recall": "Recall", "any_hit": "Any-Hit", "mrr": "MRR", "f1": "Answer F1"}
KEY_PAIRS = (("SEC+H", "F"), ("SEC", "P"), ("SEC+H", "SEC"), ("SEC+H", "SEM"))
REFERENCES = ("no-context", "oracle")
# Names shown in figure legends (the report's short strategy names). Display only:
# data, computation and the Markdown/JSON tables keep the code ids.
DISPLAY_NAMES = {"F": "Fixed-size", "SEM": "Semantic", "P": "Paragraph", "SEC": "Section",
                 "SEC+H": "Section+Heading", "no-context": "No context", "oracle": "Oracle"}

# Categorical slots 1-5 of the dataviz reference palette, in fixed strategy order
# (validated: adjacent CVD dE >= 11.8, normal-vision dE >= 20.5 on white). Four slots
# are below 3:1 contrast on white, so every figure carries direct labels or markers
# and the Markdown tables are the table view.
COLORS = {"F": "#257de0", "SEM": "#f47230", "P": "#00b894", "SEC": "#f2a600", "SEC+H": "#ee7fac"}
MARKERS = {"F": "o", "SEM": "s", "P": "^", "SEC": "D", "SEC+H": "v"}
TEXT, TEXT_2, GRID, REF_GRAY = "#191919", "#666666", "#e5e5e5", "#8a8a8a"


class AnalysisError(RuntimeError):
    pass


# --- locating runs ---------------------------------------------------------------


def config_name(path: Path) -> str:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["name"]


def latest_run(results_root: Path, name: str) -> Path:
    """Latest completed run directory of the config ``name``."""
    found = sorted(d for d in results_root.glob(f"*_{name}_*")
                   if d.is_dir() and (d / SUMMARY_FILENAME).is_file()
                   and config_name(d / "config.yaml") == name)
    if not found:
        raise AnalysisError(f"No completed run for {name} under {results_root}")
    return found[-1]


def find_runs(results_root: Path, configs_root: Path) -> dict[str, Path]:
    """Config name -> run directory, for every frozen final and RQ4 config."""
    runs = {}
    for folder in ("final/level1", "final/level2", "rq4"):
        for path in sorted((configs_root / folder).glob("*.yaml")):
            name = config_name(path)
            runs[name] = latest_run(results_root, name)
    return runs


def l1_name(strategy: str, method: str, budget: int) -> str:
    return f"l1-test-{strategy}-{method}-B{budget}"


def l2_name(strategy: str) -> str:
    return f"l2-test-{strategy}" if strategy in REFERENCES else f"l2-test-{strategy}-dense-B1000"


def read_summary(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))


def read_records(run_dir: Path) -> list[dict[str, Any]]:
    with (run_dir / PER_QUESTION_FILENAME).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --- formatting ------------------------------------------------------------------


def f3(value: float) -> str:
    return f"{value:.3f}"


def signed(value: float) -> str:
    return f"{value:+.3f}"


def table(header: Sequence[str], align: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---:" if a == "r" else "---" for a in align) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def runs_section(run_ids: Mapping[str, str]) -> list[str]:
    return ["", "Source runs:", ""] + [f"- {label}: `{rid}`" for label, rid in run_ids.items()]


def write_outputs(out: Path, stem: str, data: Mapping[str, Any], lines: Sequence[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Level 1 ---------------------------------------------------------------------


def level1_tables(runs: Mapping[str, Path]) -> tuple[dict, list[str]]:
    data: dict[str, Any] = {"runs": {}, "metrics": {}, "chunks": {}}
    counts = None
    for method in METHODS:
        for strategy in STRATEGIES:
            for budget in BUDGETS:
                name = l1_name(strategy, method, budget)
                s = read_summary(runs[name])
                if counts is None:
                    counts = s["counts"]
                elif (s["counts"]["evaluated"], s["counts"]["excluded"]) != (
                        counts["evaluated"], counts["excluded"]):
                    raise AnalysisError(f"{name} evaluates other questions than the other runs")
                data["runs"][name] = s["run_id"]
                data["metrics"][name] = s["metrics"]
                data["chunks"][strategy] = s["chunks"]
    data["counts"] = counts
    data["tau"] = s["tau"]
    data["min_match"] = s["min_match"]

    ex = counts["excluded"]
    lines = [
        "# Level 1 retrieval results (test split)",
        "",
        f"Evidence Recall@B, Any-Hit@B and MRR at tau = {data['tau']}, min_match = "
        f"{data['min_match']}. {counts['evaluated']} of {counts['questions']} test questions "
        f"evaluated ({counts['papers']} papers); excluded: {ex['unanswerable']} unanswerable, "
        f"{ex['no_evidence']} no evidence, {ex['figure_table_only']} figure/table only, "
        f"{ex['heading_only']} heading only. {counts['removed_heading_evidence']} heading evidence "
        f"entries removed in {counts['questions_with_removed_heading_evidence']} questions "
        "(design D5). Built by `experiments/analyze.py`.",
    ]
    for method in METHODS:
        label = "Dense (bge-base-en-v1.5)" if method == "dense" else "BM25"
        for metric in L1_METRICS:
            rows = []
            for strategy in STRATEGIES:
                values = [data["metrics"][l1_name(strategy, method, b)]["budget"][metric]
                          for b in BUDGETS]
                rows.append([f"`{strategy}`"] + [f3(v) for v in values])
            lines += ["", f"## {label}: {METRIC_LABELS[metric]}@B", ""]
            lines += table(["Strategy"] + [f"B = {b}" for b in BUDGETS], "lrrr", rows)
        rows = []
        for strategy in STRATEGIES:
            m = data["metrics"][l1_name(strategy, method, 1000)]
            rows.append([f"`{strategy}`"]
                        + [f3(m[f"top_{k}"]["evidence_recall"]) for k in TOP_K]
                        + [f3(m[f"top_{k}"]["any_hit"]) for k in TOP_K])
        lines += ["", f"## {label}: top-k cuts (secondary, from the B = 1000 runs)", ""]
        lines += table(["Strategy"] + [f"Recall@{k}" for k in TOP_K]
                       + [f"Any-Hit@{k}" for k in TOP_K], "lrrrrrr", rows)
    rows = [[f"`{s}`", f"{data['chunks'][s]['total']:,}", f"{data['chunks'][s]['mean_tokens']:.1f}"]
            for s in STRATEGIES]
    lines += ["", "## Chunks (test split, tuned parameters)", ""]
    lines += table(["Strategy", "Chunks", "Mean tokens"], "lrr", rows)
    lines += runs_section(data["runs"])
    return data, lines


# --- Level 2 ---------------------------------------------------------------------


def level2_tables(runs: Mapping[str, Path]) -> tuple[dict, list[str]]:
    data: dict[str, Any] = {"runs": {}, "summaries": {}}
    for strategy in STRATEGIES + REFERENCES:
        name = l2_name(strategy)
        s = read_summary(runs[name])
        data["runs"][name] = s["run_id"]
        data["summaries"][strategy] = {
            "answer_f1": s["answer_f1"], "n": s["n"], "by_type": s["by_type"],
            "unanswerable_share": s["answer_kinds"]["Unanswerable"]["share"],
            "unanswerable_on_answerable": s["unanswerable_on_answerable_questions"],
            "answer_words_mean": s["answer_words"]["mean"],
            "failed": s["counts"]["failed"], "api_calls": s["api_calls"],
            "prompt_version": s["prompt_version"], "models_returned": s["models_returned"],
        }
    first = data["summaries"]["F"]
    lines = [
        "# Level 2 end-to-end results (test split)",
        "",
        f"Answer F1 (official QASPER definition, maximum over annotators) on all "
        f"{first['n']} test questions. Dense retrieval at B = 1000, DeepSeek "
        f"(`deepseek-chat`, returned as {', '.join(first['models_returned'])}), temperature 0, "
        f"prompt version {first['prompt_version']}. The answer type of a question is the type "
        "of its best-matching annotator in that run, so the per-type counts differ slightly "
        "between runs (design D7). Built by `experiments/analyze.py`.",
        "",
    ]
    rows = []
    for strategy in STRATEGIES + REFERENCES:
        s = data["summaries"][strategy]
        label = f"`{strategy}`" if strategy in STRATEGIES else f"*{strategy}*"
        rows.append([label, f3(s["answer_f1"])]
                    + [f"{f3(s['by_type'][t]['f1'])} ({s['by_type'][t]['n']})" for t in ANSWER_TYPES]
                    + [f"{s['unanswerable_share']:.3f}", f"{s['answer_words_mean']:.2f}",
                       str(s["failed"])])
    lines += table(["Run", "Answer F1"] + [f"{TYPE_LABELS[t]} F1 (n)" for t in ANSWER_TYPES]
                   + ["`Unanswerable` share", "Mean answer words", "Failed"], "lrrrrrrrr", rows)
    lines += runs_section(data["runs"])
    return data, lines


# --- per-answer-type analysis (task 11.3) ------------------------------------------


def answer_type_analysis(runs: Mapping[str, Path]) -> tuple[dict, list[str]]:
    data: dict[str, Any] = {"runs": {}, "by_type": {}, "abstention": {}, "by_retrieval_hit": {}}
    summaries = {s: read_summary(runs[l2_name(s)]) for s in STRATEGIES + REFERENCES}
    for s in STRATEGIES + REFERENCES:
        data["runs"][l2_name(s)] = summaries[s]["run_id"]
        data["by_type"][s] = summaries[s]["by_type"]
        data["abstention"][s] = summaries[s]["unanswerable_on_answerable_questions"]

    for s in STRATEGIES:
        l1_dir, l2_dir = runs[l1_name(s, "dense", 1000)], runs[l2_name(s)]
        data["runs"][l1_name(s, "dense", 1000)] = l1_dir.name
        l1 = {r["question_id"]: r for r in load_records(l1_dir)}
        groups: dict[str, list[float]] = {"hit": [], "miss": [], "excluded": []}
        same, compared = 0, 0
        for r in read_records(l2_dir):
            r1 = l1[r["question_id"]]
            if r1["exclusion"] is not None:  # Level 1 stores no retrieval for these
                groups["excluded"].append(r["f1"])
                continue
            compared += 1
            same += ([c["chunk_id"] for c in r["retrieved"]]
                     == [c["chunk_id"] for c in r1["retrieved"]["budget"]])
            groups["hit" if r1["metrics"]["budget"]["any_hit"] else "miss"].append(r["f1"])
        data["by_retrieval_hit"][s] = {
            g: {"n": len(v), "f1": sum(v) / len(v) if v else None} for g, v in groups.items()
        }
        data["by_retrieval_hit"][s]["same_retrieval"] = {"same": same, "of": compared}

    lines = [
        "# Per-answer-type analysis (test split, task 11.3)",
        "",
        "Built by `experiments/analyze.py` from the Level 2 test runs and the Level 1 dense "
        "B = 1000 test runs. The answer type of a question is the type of its best-matching "
        "annotator in each run (design D7).",
        "",
        "## Answer F1 by type, difference to `F`",
        "",
    ]
    rows = []
    for s in STRATEGIES + REFERENCES:
        bt = data["by_type"][s]
        overall = summaries[s]["answer_f1"] - summaries["F"]["answer_f1"]
        label = f"`{s}`" if s in STRATEGIES else f"*{s}*"
        rows.append([label, signed(overall)]
                    + [signed(bt[t]["f1"] - data["by_type"]["F"][t]["f1"]) for t in ANSWER_TYPES])
    lines += table(["Run", "Overall"] + [TYPE_LABELS[t] for t in ANSWER_TYPES], "lrrrrr", rows)
    lines += [
        "",
        "## Abstention on answerable questions",
        "",
        "`Unanswerable` answers to questions that every annotator answered (no annotator "
        "marked them unanswerable).",
        "",
    ]
    rows = [[f"`{s}`" if s in STRATEGIES else f"*{s}*",
             f"{data['abstention'][s]['n']} / {data['abstention'][s]['of']}",
             f3(data["abstention"][s]["n"] / data["abstention"][s]["of"])]
            for s in STRATEGIES + REFERENCES]
    lines += table(["Run", "`Unanswerable` / answerable", "Rate"], "lrr", rows)
    lines += [
        "",
        "## Answer F1 by retrieval outcome",
        "",
        "Questions split by the Level 1 run with the same chunking and budget: *hit* means "
        "Any-Hit@1000 = 1 (at least one gold evidence paragraph covered at tau = 0.5), *miss* "
        "means none was; *excluded* are the questions Level 1 does not evaluate "
        "(unanswerable, no evidence, figure/table or heading only). \"Same retrieval\" checks "
        "that the Level 2 run packed exactly the chunks of the Level 1 run (over the evaluated questions).",
        "",
    ]
    rows = []
    for s in STRATEGIES:
        g = data["by_retrieval_hit"][s]
        rows.append([f"`{s}`"] + [f"{f3(g[k]['f1'])} ({g[k]['n']})" for k in ("hit", "miss", "excluded")]
                    + [f"{g['same_retrieval']['same']} / {g['same_retrieval']['of']}"])
    lines += table(["Strategy", "F1 on hit (n)", "F1 on miss (n)", "F1 on excluded (n)",
                    "Same retrieval"], "lrrrr", rows)
    lines += runs_section(data["runs"])
    return data, lines


# --- threshold sensitivity -------------------------------------------------------


def threshold_tables(runs: Mapping[str, Path]) -> tuple[dict, list[str]]:
    data: dict[str, Any] = {"runs": {}, "metrics": {}}
    for method in METHODS:
        for strategy in STRATEGIES:
            for budget in BUDGETS:
                name = l1_name(strategy, method, budget)
                records = load_records(runs[name])
                data["runs"][name] = runs[name].name
                data["metrics"][name] = {str(t): metrics_at(records, t)["budget"] for t in TAUS}
    lines = [
        "# Threshold sensitivity (Level 1, test split)",
        "",
        "Metrics at the budget cut recomputed from the matching blocks stored in each run's "
        "`per_question.jsonl` at coverage thresholds tau in {0.3, 0.5, 0.8} (no retrieval). "
        "Built by `experiments/analyze.py`.",
    ]
    for method in METHODS:
        label = "Dense" if method == "dense" else "BM25"
        for metric in ("evidence_recall", "any_hit"):
            rows = []
            for strategy in STRATEGIES:
                row = [f"`{strategy}`"]
                for budget in BUDGETS:
                    m = data["metrics"][l1_name(strategy, method, budget)]
                    row += [f3(m[str(t)][metric]) for t in TAUS]
                rows.append(row)
            lines += ["", f"## {label}: {METRIC_LABELS[metric]}@B", ""]
            lines += table(["Strategy"] + [f"B={b}, tau={t}" for b in BUDGETS for t in TAUS],
                           "l" + "r" * 9, rows)
        ranks = []
        for t in TAUS:
            for budget in BUDGETS:
                order = sorted(STRATEGIES, key=lambda s: -data["metrics"][
                    l1_name(s, method, budget)][str(t)]["evidence_recall"])
                ranks.append([str(t), str(budget), " > ".join(f"`{s}`" for s in order)])
        lines += ["", f"## {label}: strategy order by Recall@B", ""]
        lines += table(["tau", "B", "Order (best first)"], "rrl", ranks)
    lines += runs_section(data["runs"])
    return data, lines


# --- significance (task 11.2) ----------------------------------------------------


def significance_tables(runs: Mapping[str, Path], n_resamples: int, seed: int) -> tuple[dict, list[str]]:
    tests = []
    for a, b in KEY_PAIRS:
        for method, budgets in (("dense", BUDGETS), ("bm25", (1000,))):
            for budget in budgets:
                for metric in L1_METRICS:
                    ra, rb = runs[l1_name(a, method, budget)], runs[l1_name(b, method, budget)]
                    r = compare_runs(ra, rb, metric, n_resamples=n_resamples, seed=seed)
                    tests.append({"level": 1, "pair": [a, b], "method": method, "budget": budget, **r})
        ra, rb = runs[l2_name(a)], runs[l2_name(b)]
        r = compare_runs(ra, rb, "f1", n_resamples=n_resamples, seed=seed)
        tests.append({"level": 2, "pair": [a, b], "method": "dense", "budget": 1000, **r})
    data = {"n_resamples": n_resamples, "confidence": 0.95, "seed": seed, "tests": tests}

    lines = [
        "# Paired bootstrap significance tests (test split, task 11.2)",
        "",
        f"Mean difference a - b over the same questions and its 95% percentile interval from "
        f"{n_resamples:,} paired bootstrap resamples (seed {seed}, `sarag.stats`, design D7). "
        "*Sig.* marks an interval that excludes 0. Level 1 metrics use the budget cut at tau = "
        "0.5 over the evaluated questions; Level 2 uses Answer F1 over all questions. "
        f"{len(tests)} comparisons are reported; the intervals are not corrected for multiple "
        "comparisons. Built by `experiments/analyze.py`.",
    ]
    for a, b in KEY_PAIRS:
        rows = []
        for t in tests:
            if t["pair"] != [a, b]:
                continue
            setting = (f"L1 {t['method']}, B = {t['budget']}" if t["level"] == 1
                       else "L2 dense, B = 1000")
            rows.append([setting, METRIC_LABELS[t["metric"]], str(t["n"]), f3(t["mean_a"]),
                         f3(t["mean_b"]), signed(t["mean_diff"]),
                         f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}]",
                         "yes" if t["significant"] else ""])
        lines += ["", f"## `{a}` vs `{b}`", ""]
        lines += table(["Setting", "Metric", "n", f"`{a}`", f"`{b}`", "Difference", "95% CI", "Sig."],
                       "llrrrrll", rows)
    used = {}
    for t in tests:
        used[t["run_a"]] = None
        used[t["run_b"]] = None
    lines += ["", "Source runs:", ""] + [f"- `{rid}`" for rid in sorted(used)]
    data["runs"] = sorted(used)
    return data, lines


# --- figures ---------------------------------------------------------------------


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white",
                metadata={"Software": None})


def _line_panel(ax, xs, series: Mapping[str, Sequence[float]], title: str, xlabel: str) -> None:
    """One line per strategy; identity is carried by colour, marker shape and the legend."""
    for s, ys in series.items():
        ax.plot(xs, ys, color=COLORS[s], linewidth=2, marker=MARKERS[s], markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=DISPLAY_NAMES[s])
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT_2)
    _style(ax)


def _data_ylim(*series: Mapping[str, Sequence[float]], pad: float = 0.03) -> tuple[float, float]:
    values = [v for s in series for ys in s.values() for v in ys]
    return max(0.0, min(values) - pad), min(1.0, max(values) + pad)


def make_figures(l1: Mapping, l2: Mapping, thr: Mapping, rq4: Mapping, figures: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "sarag"})
    written = []

    # 1. Evidence Recall@B vs budget, dense and BM25
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    panels = {m: {s: [l1["metrics"][l1_name(s, m, b)]["budget"]["evidence_recall"]
                      for b in BUDGETS] for s in STRATEGIES} for m in METHODS}
    for ax, method in zip(axes, METHODS, strict=True):
        _line_panel(ax, list(BUDGETS), panels[method],
                    "Dense retrieval" if method == "dense" else "BM25", "Token budget B")
        ax.set_xticks(BUDGETS)
    axes[0].set_ylim(*_data_ylim(*panels.values()))
    axes[0].set_ylabel("Evidence Recall@B", fontsize=9, color=TEXT_2)
    axes[0].legend(frameon=False, fontsize=8, ncols=5, loc="upper left",
                   bbox_to_anchor=(0, -0.16))
    _save(fig, figures / "level1_recall_vs_budget.png")
    plt.close(fig)
    written.append("level1_recall_vs_budget.png")

    # 2. Answer F1 by answer type (grouped bars), with oracle and no-context as reference ticks
    groups = ("overall",) + ANSWER_TYPES
    labels = ["Overall"] + [TYPE_LABELS[t] for t in ANSWER_TYPES]

    def f1_of(s: str, g: str) -> float:
        summ = l2["summaries"][s]
        return summ["answer_f1"] if g == "overall" else summ["by_type"][g]["f1"]

    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.15
    for i, s in enumerate(STRATEGIES):
        xs = [g + (i - 2) * width for g in range(len(groups))]
        ax.bar(xs, [f1_of(s, g) for g in groups], width=width, color=COLORS[s],
               edgecolor="white", linewidth=1, label=DISPLAY_NAMES[s])
    for ref, style in (("oracle", "--"), ("no-context", ":")):
        for gi, g in enumerate(groups):
            ax.hlines(f1_of(ref, g), gi - 2.6 * width, gi + 2.6 * width, colors=REF_GRAY,
                      linestyles=style, linewidth=1.5, label=DISPLAY_NAMES[ref] if gi == 0 else None)
    ax.set_xticks(range(len(groups)), labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Answer F1", fontsize=9, color=TEXT_2)
    ax.set_title("Answer F1 by gold answer type (test, dense, B = 1000)", fontsize=10,
                 color=TEXT, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncols=7, loc="upper left", bbox_to_anchor=(0, -0.1))
    _save(fig, figures / "level2_f1_by_type.png")
    plt.close(fig)
    written.append("level2_f1_by_type.png")

    # 3. Threshold sensitivity, dense B = 1000
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    series = {s: [thr["metrics"][l1_name(s, "dense", 1000)][str(t)]["evidence_recall"] for t in TAUS]
              for s in STRATEGIES}
    _line_panel(ax, list(TAUS), series, "Evidence Recall@1000 vs coverage threshold (dense)",
                "Coverage threshold τ")
    ax.set_ylim(*_data_ylim(series))
    ax.set_xticks(TAUS)
    ax.set_ylabel("Evidence Recall@1000", fontsize=9, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _save(fig, figures / "threshold_sensitivity.png")
    plt.close(fig)
    written.append("threshold_sensitivity.png")

    # 4. RQ4: Recall@1000 by structure source
    sources = ("qasper", "pdf-parser", "plaintext")
    source_labels = {"qasper": "QASPER text", "pdf-parser": "Docling PDF", "plaintext": "Plain text"}
    by_key = {(r["source"], r["strategy"]): r["metrics"]["evidence_recall"] for r in rq4["rows"]}
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    width = 0.32
    for i, s in enumerate(("F", "SEC+H")):
        xs = [k + (i - 0.5) * width for k in range(len(sources))]
        values = [by_key[(src, s)] for src in sources]
        ax.bar(xs, values, width=width, color=COLORS[s], edgecolor="white", linewidth=1,
               label=DISPLAY_NAMES[s])
        for x, v in zip(xs, values, strict=True):
            ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(sources)), [source_labels[s] for s in sources])
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Evidence Recall@1000", fontsize=9, color=TEXT_2)
    ax.set_title("RQ4: structure source (100 test papers, dense)", fontsize=10, color=TEXT, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _save(fig, figures / "rq4_recall.png")
    plt.close(fig)
    written.append("rq4_recall.png")
    return written


# --- main ------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--configs-root", type=Path, default=Path("experiments/configs"))
    parser.add_argument("--out", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    runs = find_runs(args.results_root, args.configs_root)
    l1, l1_lines = level1_tables(runs)
    write_outputs(args.out, "level1_test", l1, l1_lines)
    l2, l2_lines = level2_tables(runs)
    write_outputs(args.out, "level2_test", l2, l2_lines)
    types, type_lines = answer_type_analysis(runs)
    write_outputs(args.out, "answer_types_test", types, type_lines)
    thr, thr_lines = threshold_tables(runs)
    write_outputs(args.out, "threshold_sensitivity_test", thr, thr_lines)
    rq4_dirs = [runs[n] for n in sorted(runs) if n.startswith("rq4-")]
    rq4, rq4_lines = build_rq4_report(rq4_dirs)
    write_outputs(args.out, "rq4_level1", rq4, rq4_lines)
    sig, sig_lines = significance_tables(runs, args.resamples, args.seed)
    write_outputs(args.out, "significance_test", sig, sig_lines)
    figures = make_figures(l1, l2, thr, rq4, args.figures)

    sources = {
        "level1_test": sorted(l1["runs"].values()),
        "level2_test": sorted(l2["runs"].values()),
        "answer_types_test": sorted(types["runs"].values()),
        "threshold_sensitivity_test": sorted(thr["runs"].values()),
        "rq4_level1": sorted(r["run_id"] for r in rq4["rows"]),
        "significance_test": sig["runs"],
        "figures": {
            "level1_recall_vs_budget.png": sorted(l1["runs"].values()),
            "level2_f1_by_type.png": sorted(l2["runs"].values()),
            "threshold_sensitivity.png": sorted(thr["runs"][l1_name(s, "dense", 1000)]
                                                for s in STRATEGIES),
            "rq4_recall.png": sorted(r["run_id"] for r in rq4["rows"]),
        },
    }
    (args.out / "analysis_sources.json").write_text(json.dumps(sources, indent=2) + "\n",
                                                    encoding="utf-8")
    print(f"Tables written to {args.out}, figures to {args.figures}: {', '.join(figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
