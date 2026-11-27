"""Qualitative examples where chunking strategies differ (task 11.3).

Usage::

    python experiments/qualitative_examples.py

Selection uses saved records only: the Level 2 test runs (answers, Answer F1) and the
Level 1 dense B = 1000 test runs (Evidence Recall@1000 of the same retrieval). For
each contrast below, the candidates are the Level 1-evaluated test questions where
the first strategy beats the second by at least 0.5 in both Evidence Recall@1000
and Answer F1. They are ordered by recall difference, then F1 difference, then the
first strategy's F1 (all descending), then question id, and the first candidate
from a paper not used yet is taken. The rule is fixed in advance, so the examples
are not hand-picked; the ``F`` over ``SEC+H`` contrast is included as a counter-example.

The retrieved chunk *texts* are not stored in run records (only ids, ranks, scores
and lengths), so each example paper is chunked again with the run's frozen
parameters. Chunking is deterministic; every rebuilt chunk is checked against the
stored id and token count, and the last chunk is truncated to its stored length as
in budget packing. No retrieval or generation is run.

Writes ``results/tables/qualitative_examples.json`` and ``.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from analyze import STRATEGIES, find_runs, l1_name, l2_name, read_records
from sarag.chunking import chunk_document
from sarag.evaluation import covered_fraction
from sarag.level1 import load_records
from sarag.retrieval import truncate_chunk

CONTRASTS = (
    ("SEC+H", "F", "Structure-aware vs fixed-size chunking (RQ1/RQ2)"),
    ("F", "SEC+H", "Counter-example: fixed-size chunking wins"),
    ("SEC+H", "SEC", "Heading context: same boundaries, with and without the prefix (RQ3)"),
    ("SEC", "P", "Section-level merging vs single paragraphs (RQ3)"),
    ("SEC+H", "SEM", "Structure-aware vs semantic chunking"),
)
MIN_DIFF = 0.5


def chunk_coverage(record: dict[str, Any], rank: int) -> float:
    """Best coverage of any gold evidence entry by the chunk at ``rank`` alone."""
    best = 0.0
    for annotator in record["annotators"]:
        for entry in annotator["budget"]:
            blocks = entry["blocks"]
            if rank <= len(blocks):
                best = max(best, covered_fraction(entry["n_tokens"], [blocks[rank - 1]]))
    return best


def select(l1: dict[str, dict], l2: dict[str, dict]) -> list[dict[str, Any]]:
    chosen, used_papers = [], set()
    questions = sorted(q for q, r in l1["F"].items() if r["exclusion"] is None)
    for a, b, title in CONTRASTS:
        candidates = []
        for q in questions:
            rec = {s: l1[s][q]["metrics"]["budget"]["evidence_recall"] for s in (a, b)}
            f1 = {s: l2[s][q]["f1"] for s in (a, b)}
            d_rec, d_f1 = rec[a] - rec[b], f1[a] - f1[b]
            if d_rec >= MIN_DIFF and d_f1 >= MIN_DIFF:
                candidates.append((-d_rec, -d_f1, -f1[a], q))
        candidates.sort()
        pick = next((c for c in candidates if l1["F"][c[3]]["paper_id"] not in used_papers), None)
        if pick is None:
            chosen.append({"contrast": [a, b], "title": title, "question_id": None,
                           "candidates": 0})
            continue
        q = pick[3]
        used_papers.add(l1["F"][q]["paper_id"])
        chosen.append({"contrast": [a, b], "title": title, "question_id": q,
                       "candidates": len(candidates)})
    return chosen


def rebuild_chunks(paper, strategy: str, params: dict, l2_record: dict, counter, embedder) -> list:
    chunks = {c.id: c for c in chunk_document(paper.document, strategy, params,
                                              counter=counter, embedder=embedder)}
    rebuilt = []
    for item in l2_record["retrieved"]:
        chunk = chunks[item["chunk_id"]]
        if item["truncated"]:
            chunk = truncate_chunk(chunk, item["n_tokens"], counter)
        if chunk.n_tokens != item["n_tokens"]:
            raise AssertionError(f"{chunk.id}: rebuilt {chunk.n_tokens} tokens, run has {item['n_tokens']}")
        rebuilt.append(chunk)
    return rebuilt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--configs-root", type=Path, default=Path("experiments/configs"))
    parser.add_argument("--out", type=Path, default=Path("results/tables/qualitative_examples"))
    args = parser.parse_args(argv)

    runs = find_runs(args.results_root, args.configs_root)
    l1 = {s: {r["question_id"]: r for r in load_records(runs[l1_name(s, "dense", 1000)])}
          for s in STRATEGIES}
    l2 = {s: {r["question_id"]: r for r in read_records(runs[l2_name(s)])} for s in STRATEGIES}
    params = {}
    for s in STRATEGIES:
        with (runs[l2_name(s)] / "config.yaml").open(encoding="utf-8") as f:
            params[s] = yaml.safe_load(f)["chunking"]["params"]
    chosen = select(l1, l2)

    from sarag.embedding import default_embedder
    from sarag.qasper import load_split
    from sarag.tokens import default_counter

    papers = {p.document.id: p for p in load_split("test")}
    counter, embedder = default_counter(), default_embedder()

    examples = []
    for pick in chosen:
        q = pick["question_id"]
        if q is None:
            examples.append(pick)
            continue
        base = l2["F"][q]
        paper = papers[base["paper_id"]]
        evidence = [{"annotation_id": a["annotation_id"], "evidence": a["evidence"]}
                    for a in l1["F"][q]["annotators"]]
        per_strategy = {}
        for s in STRATEGIES:
            r2, r1 = l2[s][q], l1[s][q]
            chunks = rebuild_chunks(paper, s, params[s], r2, counter, embedder)
            cited = {c["chunk_id"] for c in r2["citations"]}
            per_strategy[s] = {
                "evidence_recall": r1["metrics"]["budget"]["evidence_recall"],
                "any_hit": r1["metrics"]["budget"]["any_hit"],
                "answer": r2["answer"],
                "raw_answer": r2["raw_answer"],
                "f1": r2["f1"],
                "run_ids": {"level1": runs[l1_name(s, "dense", 1000)].name,
                            "level2": runs[l2_name(s)].name},
                "retrieved": [
                    {"rank": item["rank"], "chunk_id": item["chunk_id"],
                     "score": item["score"], "n_tokens": item["n_tokens"],
                     "truncated": item["truncated"],
                     "sections": [paper.document.sections[i].name for i in item["sections"]],
                     "best_evidence_coverage": chunk_coverage(r1, item["rank"]),
                     "cited": item["chunk_id"] in cited,
                     "prefix": chunk.prefix, "text": chunk.text}
                    for item, chunk in zip(r2["retrieved"], chunks, strict=True)
                ],
            }
        examples.append({**pick, "paper_id": paper.document.id, "paper_title": paper.document.title,
                         "question": base["question"], "gold_answers": base["gold"],
                         "gold_evidence": evidence, "strategies": per_strategy})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps({"min_diff": MIN_DIFF, "examples": examples}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    args.out.with_suffix(".md").write_text("\n".join(render(examples)) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}.md/.json with {sum(e['question_id'] is not None for e in examples)} examples")
    return 0


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render(examples: list[dict[str, Any]]) -> list[str]:
    lines = [
        "# Qualitative examples (test split, task 11.3)",
        "",
        "Generated by `experiments/qualitative_examples.py` from the Level 2 test runs and the "
        "Level 1 dense B = 1000 test runs. Selection rule (fixed, not hand-picked): for each "
        f"contrast *a* vs *b*, the evaluated test questions where *a* beats *b* by at least "
        f"{MIN_DIFF} in both Evidence Recall@1000 and Answer F1, ordered by recall difference, "
        "F1 difference and *a*'s F1; one question per paper. Retrieved chunks are rebuilt by "
        "re-chunking the paper with the frozen parameters (checked against the stored ids and "
        "lengths). *Cov.* is the best coverage of any gold evidence entry by that chunk alone; "
        "a chunk counts toward recall when the union of chunks covers an entry to at least 0.5.",
    ]
    for n, ex in enumerate(examples, start=1):
        a, b = ex["contrast"]
        lines += ["", f"## Example {n}: {ex['title']}", ""]
        if ex["question_id"] is None:
            lines.append(f"No test question met the rule for `{a}` over `{b}`.")
            continue
        lines += [
            f"- **Paper:** {ex['paper_title']} ({ex['paper_id']})",
            f"- **Question:** {ex['question'].strip()} (`{ex['question_id']}`)",
            f"- **Contrast:** `{a}` over `{b}` ({ex['candidates']} questions met the rule)",
            "- **Gold answers:** " + "; ".join(
                f"{g['type']}: \"{g['answer'].strip()}\"" for g in ex["gold_answers"]),
            "",
            "**Gold evidence** (textual, section headings removed):",
            "",
        ]
        seen = []
        for annotator in ex["gold_evidence"]:
            for e in annotator["evidence"]:
                if e not in seen:
                    seen.append(e)
        lines += [f"> {e}" + ("\n>" if i < len(seen) - 1 else "") for i, e in enumerate(seen)]
        lines += ["", "| Strategy | Recall@1000 | Any-Hit | Answer | F1 |", "|---|---:|---:|---|---:|"]
        for s, d in ex["strategies"].items():
            lines.append(f"| `{s}` | {d['evidence_recall']:.2f} | {d['any_hit']:.0f} "
                         f"| {_cell(d['answer'])} | {d['f1']:.2f} |")
        for s, d in ex["strategies"].items():
            lines += ["", f"<details><summary>Retrieved chunks for <code>{s}</code> "
                      f"(answer: {_cell(d['raw_answer'] or '')})</summary>", ""]
            lines += ["| Rank | Score | Section | Tokens | Cov. | Cited |",
                      "|---:|---:|---|---:|---:|:---:|"]
            for c in d["retrieved"]:
                tokens = f"{c['n_tokens']}{' (cut)' if c['truncated'] else ''}"
                lines.append(f"| {c['rank']} | {c['score']:.3f} | {_cell(' / '.join(c['sections']))} "
                             f"| {tokens} | {c['best_evidence_coverage']:.2f} "
                             f"| {'yes' if c['cited'] else ''} |")
            lines.append("")
            for c in d["retrieved"]:
                head = f"**[{c['rank']}]** `{c['chunk_id']}`"
                if c["prefix"]:
                    head += f" (prefix: *{c['prefix']}*)"
                lines += [head, "", "```text", c["text"], "```", ""]
            lines.append("</details>")
        lines += ["", "Runs: " + ", ".join(
            f"`{d['run_ids']['level2']}`" for d in ex["strategies"].values())]
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
