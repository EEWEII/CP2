"""Generation smoke test on validation questions with `SEC+H` (task 6.5).

Usage::

    python experiments/smoke_generation.py            # 20 questions, 5 per answer type
    python experiments/smoke_generation.py --per-type 3

Questions are sampled from the validation split with a fixed seed, stratified by
the first annotator's answer type, so yes/no and unanswerable questions are
always present. Each question is answered from `SEC+H` chunks retrieved densely
under a budget of B = 1000 tokens. LLM calls go through the shared SQLite cache,
so a rerun makes no new API calls.

Writes a run directory under ``results/`` (``config.yaml``, ``answers.jsonl``,
``summary.json``) and the tracked tables
``results/tables/generation_smoke_validation.{json,md}`` with every answer next
to the gold answers, for manual checking, and the answer-length statistics.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from sarag.cache import DEFAULT_MODEL_ID, EmbeddingCache, LLMCache
from sarag.chunking import chunk_document, resolve_params
from sarag.config import create_run_dir
from sarag.generation import PROMPT_VERSION, UNANSWERABLE, blocks_from_chunks, generate_answer
from sarag.llm import DEFAULT_BASE_URL, DEFAULT_MODEL, DeepSeekClient
from sarag.qasper import PARQUET_REVISION, AnswerType, load_split
from sarag.retrieval import make_retriever, pack_budget
from sarag.tokens import default_counter

STRATEGY = "SEC+H"
BUDGET = 1000
SEED = 13
TYPES = [t.value for t in AnswerType]


def words(text: str) -> int:
    return len(text.split())


def length_stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2),
        "median": statistics.median(values),
        "max": max(values),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--per-type", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args(argv)

    client = DeepSeekClient(cache=LLMCache())  # fails here, before any question, without a key
    papers = load_split("validation")
    by_type: dict[str, list] = {t: [] for t in TYPES}
    for paper in papers:
        for question in paper.questions:
            by_type[question.annotations[0].answer_type.value].append((paper, question))
    rng = random.Random(args.seed)
    sample = [item for t in TYPES for item in rng.sample(by_type[t], args.per_type)]

    params = resolve_params(STRATEGY)
    config = {
        "name": "gen-smoke-val-SEC+H-dense-B1000",
        "level": 2,
        "split": "validation",
        "tuning": False,
        "sample": {"per_type": args.per_type, "seed": args.seed, "stratify": "first_annotator"},
        "chunking": {"strategy": STRATEGY, "params": params},
        "retrieval": {"method": "dense", "budget": BUDGET, "embedding_model": DEFAULT_MODEL_ID},
        "generation": {"mode": "retrieval", "prompt_version": PROMPT_VERSION,
                       "model": client.model, "base_url": DEFAULT_BASE_URL,
                       "params": client.params},
        "data": {"dataset": "allenai/qasper", "revision": PARQUET_REVISION},
    }
    run_dir = create_run_dir(config, args.results_root)

    counter = default_counter()
    retriever = make_retriever("dense", cache=EmbeddingCache())
    rows = []
    for paper, question in sample:
        chunks = chunk_document(paper.document, STRATEGY, params, counter=counter,
                                embedder=retriever.embedder)
        index = retriever.index(chunks, params)
        retrieved = pack_budget(index.rank(question.text), BUDGET, counter)
        blocks = blocks_from_chunks(paper.document, retrieved)
        result = generate_answer(client, question.text, blocks)
        rows.append({
            "question_id": question.id,
            "paper_id": paper.document.id,
            "question": question.text,
            "sample_type": question.annotations[0].answer_type.value,
            "gold": [{"type": a.answer_type.value, "answer": a.answer_text}
                     for a in question.annotations],
            "raw_answer": result.answer.raw,
            "answer": result.answer.text,
            "citations": [{"number": c.number, "chunk_id": c.chunk_id,
                           "sections": list(c.section_names)} for c in result.answer.citations],
            "invalid_citations": list(result.answer.invalid),
            "n_blocks": len(blocks),
            "model": result.model,
            "finish_reason": result.finish_reason,
            "usage": result.usage,
            "cached": result.cached,
        })

    answers = [r["answer"] for r in rows]
    pred_words = [words(a) for a in answers]
    gold_words = [words(g["answer"]) for r in rows for g in r["gold"]]
    special = Counter(a if a in ("Yes", "No", UNANSWERABLE) else "other" for a in answers)
    near_special = [a for a in answers if a.strip(" .").lower() in ("yes", "no", "unanswerable")
                    and a not in ("Yes", "No", UNANSWERABLE)]
    summary = {
        "run_id": run_dir.name,
        "questions": len(rows),
        "sample": config["sample"],
        "prompt_version": PROMPT_VERSION,
        "model": sorted({r["model"] for r in rows}),
        "api_calls": client.api_calls,
        "cache": {"hits": client.cache.hits, "misses": client.cache.misses},
        "answer_kinds": dict(special),
        "non_exact_special_answers": near_special,
        "answers_with_citations": sum(1 for r in rows if r["citations"]),
        "invalid_citations": sum(len(r["invalid_citations"]) for r in rows),
        "truncated_by_max_tokens": sum(1 for r in rows if r["finish_reason"] == "length"),
        "answer_words": length_stats(pred_words),
        "answer_words_by_sample_type": {
            t: length_stats([words(r["answer"]) for r in rows if r["sample_type"] == t])
            for t in TYPES
        },
        "gold_answer_words": length_stats(gold_words),
    }

    with (run_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    table = {"summary": summary, "answers": [
        {k: r[k] for k in ("question_id", "question", "sample_type", "gold", "answer",
                           "raw_answer")} for r in rows]}
    (args.tables_dir / "generation_smoke_validation.json").write_text(
        json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.tables_dir / "generation_smoke_validation.md").write_text(
        render_markdown(summary, rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(summary: dict, rows: list[dict]) -> str:
    s = summary
    lines = [
        "# Generation smoke test (validation, `SEC+H`, dense, B = 1000)",
        "",
        f"Run `{s['run_id']}`, prompt version {s['prompt_version']}, "
        f"model {', '.join(s['model'])}, {s['questions']} questions "
        f"({s['sample']['per_type']} per answer type of the first annotator, "
        f"seed {s['sample']['seed']}).",
        "",
        "## Answer lengths (words, citations removed)",
        "",
        "| Group | n | mean | median | max |",
        "|---|---|---|---|---|",
    ]
    groups = [("All answers", s["answer_words"])]
    groups += [(f"Sample type `{t}`", v) for t, v in s["answer_words_by_sample_type"].items()]
    groups += [("Gold answers (all annotators)", s["gold_answer_words"])]
    for name, st in groups:
        lines.append(f"| {name} | {st['n']} | {st.get('mean', '')} | {st.get('median', '')} "
                     f"| {st.get('max', '')} |")
    lines += [
        "",
        f"Answer kinds: {', '.join(f'{k} {v}' for k, v in sorted(s['answer_kinds'].items()))}. "
        f"Non-exact Yes/No/Unanswerable variants: {len(s['non_exact_special_answers'])}. "
        f"Answers with citations: {s['answers_with_citations']}; invalid citations dropped: "
        f"{s['invalid_citations']}; cut by max_tokens: {s['truncated_by_max_tokens']}.",
        "",
        "## Answers",
        "",
        "| # | Type | Question | Gold (per annotator) | Answer |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        gold = " / ".join(g["answer"] for g in r["gold"])
        lines.append(f"| {i} | {r['sample_type']} | {_cell(r['question'])} | {_cell(gold)} "
                     f"| {_cell(r['answer'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
