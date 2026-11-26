"""Level 2 runs: retrieve, generate with DeepSeek, and score Answer F1 (design D7, D8).

A run is configured by a YAML file such as::

    name: l2-val-SEC+H-dense-B1000
    split: validation
    tuning: false
    questions: {limit: 50, seed: 13}   # optional: a seeded sample (all questions if omitted)
    chunking:
      strategy: SEC+H
      params: {target: 256}
    retrieval:
      method: dense
      budget: 1000
    generation:
      mode: retrieval                  # or oracle / no-context (then no chunking/retrieval)
      model: deepseek-chat
      params: {temperature: 0.0, max_tokens: 256}
      concurrency: 4
      max_attempts: 6

The prompt version (:data:`sarag.generation.PROMPT_VERSION`) is recorded in the
resolved config. A config that names another ``prompt_version`` is refused, so a
frozen config cannot silently run with a changed prompt.

**Resuming.** Every LLM response is stored in the SQLite cache as soon as it
arrives. Rerunning an interrupted config builds the same prompts (retrieval and
chunking are deterministic), so answered questions come from the cache and only
the rest call the API. Each run, including a resumed one, writes a new run
directory; an interrupted run leaves a directory without ``summary.json``.

**Failures.** A question whose LLM call still fails after the retries is recorded
with its error and scored as the empty answer (F1 0). Rerunning retries it.

The run directory holds ``config.yaml``, ``per_question.jsonl`` (one record per
question: retrieved chunks, raw and clean answer, citations, per-annotator F1, the
best-matching type) and ``summary.json`` (overall and per-type Answer F1 with
counts, answer kinds, answer lengths, API calls and cache use).
"""

from __future__ import annotations

import copy
import json
import random
import statistics
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from sarag.answer_eval import score_answer, summarise_scores
from sarag.cache import EmbeddingCache, LLMCache
from sarag.chunking import chunk_document
from sarag.config import ConfigError, create_run_dir
from sarag.generation import (
    MODES,
    PROMPT_VERSION,
    UNANSWERABLE,
    ContextBlock,
    blocks_from_chunks,
    generate_answer,
    oracle_blocks,
)
from sarag.level1 import (
    PER_QUESTION_FILENAME,
    SUMMARY_FILENAME,
    _chunk_record,
    check_split_discipline,
    resolve_chunking,
    resolve_retrieval,
)
from sarag.llm import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_PARAMS, DeepSeekClient, LLMCallError
from sarag.qasper import PARQUET_REVISION, SPLITS, QasperPaper, Question
from sarag.retrieval import ScoredChunk, make_retriever, pack_budget
from sarag.tokens import TokenCounter, default_counter

_TOP_LEVEL_KEYS = {"name", "level", "split", "tuning", "questions", "chunking", "retrieval",
                   "generation", "notes"}
_GENERATION_KEYS = {"mode", "model", "base_url", "params", "concurrency", "max_attempts",
                    "prompt_version"}
SPECIAL_ANSWERS = ("Yes", "No", UNANSWERABLE)


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{name} must be a positive integer, got {value!r}")
    return value


def resolve_level2_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a Level 2 config and fill in defaults."""
    cfg = copy.deepcopy(dict(config))
    unknown = sorted(set(cfg) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(f"Unknown config key(s) {unknown}")
    cfg.setdefault("level", 2)
    if cfg["level"] != 2:
        raise ConfigError(f"Expected a Level 2 config, got level {cfg['level']!r}")
    if cfg.get("split") not in SPLITS:
        raise ConfigError(f"split must be one of {SPLITS}, got {cfg.get('split')!r}")
    cfg["tuning"] = bool(cfg.get("tuning", False))
    check_split_discipline(cfg)

    generation = dict(cfg.get("generation") or {})
    unknown = sorted(set(generation) - _GENERATION_KEYS)
    if unknown:
        raise ConfigError(f"Unknown generation key(s) {unknown}")
    generation.setdefault("mode", "retrieval")
    if generation["mode"] not in MODES:
        raise ConfigError(f"generation.mode must be one of {MODES}, got {generation['mode']!r}")
    requested = generation.get("prompt_version", PROMPT_VERSION)
    if requested != PROMPT_VERSION:
        raise ConfigError(
            f"Config asks for prompt version {requested!r}, but the code has version "
            f"{PROMPT_VERSION}"
        )
    generation["prompt_version"] = PROMPT_VERSION
    generation.setdefault("model", DEFAULT_MODEL)
    generation.setdefault("base_url", DEFAULT_BASE_URL)
    generation["params"] = {**DEFAULT_PARAMS, **dict(generation.get("params") or {})}
    generation["concurrency"] = _positive_int("generation.concurrency",
                                              generation.get("concurrency", 4))
    generation["max_attempts"] = _positive_int("generation.max_attempts",
                                               generation.get("max_attempts", 6))
    cfg["generation"] = generation

    if generation["mode"] == "retrieval":
        cfg["chunking"] = resolve_chunking(cfg.get("chunking"))
        cfg["retrieval"] = resolve_retrieval(cfg.get("retrieval"), with_top_k=False)
    else:
        present = [k for k in ("chunking", "retrieval") if cfg.get(k)]
        if present:
            raise ConfigError(f"{generation['mode']} mode uses no {' or '.join(present)}")
        cfg.pop("chunking", None)
        cfg.pop("retrieval", None)

    questions = dict(cfg.get("questions") or {})
    unknown = sorted(set(questions) - {"limit", "seed"})
    if unknown:
        raise ConfigError(f"Unknown questions key(s) {unknown}")
    if questions.get("limit") is not None:
        _positive_int("questions.limit", questions["limit"])
    seed = questions.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ConfigError(f"questions.seed must be an integer, got {seed!r}")
    cfg["questions"] = {"limit": questions.get("limit"), "seed": seed}
    cfg["data"] = {"dataset": "allenai/qasper", "revision": PARQUET_REVISION}
    return cfg


def select_questions(
    papers: Sequence[QasperPaper], limit: int | None, seed: int | None
) -> list[tuple[QasperPaper, Question]]:
    """All questions, the first ``limit``, or a seeded sample of ``limit``; in split order."""
    items = [(paper, q) for paper in papers for q in paper.questions]
    if limit is None or limit >= len(items):
        return items
    if seed is None:
        return items[:limit]
    chosen = set(random.Random(seed).sample(range(len(items)), limit))
    return [item for i, item in enumerate(items) if i in chosen]


def _words(text: str) -> int:
    return len(text.split())


def _length_stats(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": round(statistics.fmean(values), 2),
            "median": statistics.median(values), "max": max(values)}


def _prepare(
    selected: Sequence[tuple[QasperPaper, Question]],
    cfg: Mapping[str, Any],
    retriever: Any,
    embedder: Any,
    counter: TokenCounter,
) -> list[tuple[QasperPaper, Question, tuple[ContextBlock, ...], tuple[ScoredChunk, ...]]]:
    """Context blocks for every selected question (each paper is chunked and indexed once)."""
    mode = cfg["generation"]["mode"]
    prepared = []
    index, indexed_paper = None, None
    for paper, question in selected:
        retrieved: tuple[ScoredChunk, ...] = ()
        if mode == "retrieval":
            if indexed_paper is not paper:
                strategy, params = cfg["chunking"]["strategy"], cfg["chunking"]["params"]
                chunks = chunk_document(paper.document, strategy, params, counter=counter,
                                        embedder=embedder)
                index, indexed_paper = retriever.index(chunks, params), paper
            retrieved = pack_budget(index.rank(question.text), cfg["retrieval"]["budget"], counter)
            blocks = blocks_from_chunks(paper.document, retrieved)
        elif mode == "oracle":
            blocks = oracle_blocks(question, paper.document)
        else:
            blocks = ()
        prepared.append((paper, question, blocks, retrieved))
    return prepared


def _record(paper, question, blocks, retrieved, outcome) -> dict[str, Any]:
    record: dict[str, Any] = {
        "question_id": question.id,
        "paper_id": paper.document.id,
        "question": question.text,
        "n_blocks": len(blocks),
    }
    if retrieved:
        record["retrieved"] = [_chunk_record(r) for r in retrieved]
        record["context_tokens"] = sum(r.chunk.n_tokens for r in retrieved)
    if isinstance(outcome, LLMCallError):
        record.update(raw_answer=None, answer="", citations=[], invalid_citations=[],
                      model=None, finish_reason=None, usage={}, cached=False,
                      api_calls=outcome.attempts, error=str(outcome))
    else:
        answer = outcome.answer
        record.update(
            raw_answer=answer.raw,
            answer=answer.text,
            citations=[{"number": c.number, "chunk_id": c.chunk_id,
                        "sections": list(c.section_names),
                        "provenance": [[s.section_index, s.paragraph_index, s.start, s.end]
                                           for s in c.provenance]}
                       for c in answer.citations],
            invalid_citations=list(answer.invalid),
            model=outcome.model,
            finish_reason=outcome.finish_reason,
            usage=outcome.usage,
            cached=outcome.cached,
            api_calls=outcome.attempts,
            error=None,
        )
    score = score_answer(record["answer"], question)
    record["gold"] = [{"annotation_id": a.annotation_id, "type": a.answer_type.value,
                       "answer": a.answer_text} for a in question.annotations]
    record["f1"] = score.f1
    record["f1_per_annotator"] = list(score.per_annotator)
    record["answer_type"] = score.answer_type
    record["best_annotation_id"] = score.annotation_id
    return record


def summarise(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    answers = [r["answer"] for r in records if r["error"] is None]
    kinds = Counter(a if a in SPECIAL_ANSWERS else "other" for a in answers)
    n = len(answers)
    answerable = [r for r in records if r["error"] is None
                  and all(g["type"] != "unanswerable" for g in r["gold"])]
    return {
        **summarise_scores((r["f1"], r["answer_type"]) for r in records),
        "counts": {"questions": len(records), "answered": n,
                   "failed": sum(1 for r in records if r["error"] is not None)},
        "answer_kinds": {k: {"n": kinds.get(k, 0), "share": kinds.get(k, 0) / n if n else 0.0}
                         for k in (*SPECIAL_ANSWERS, "other")},
        "unanswerable_on_answerable_questions": {
            "n": sum(1 for r in answerable if r["answer"] == UNANSWERABLE),
            "of": len(answerable),
        },
        "answer_words": _length_stats([_words(a) for a in answers]),
        "gold_answer_words": _length_stats([_words(g["answer"]) for r in records
                                            for g in r["gold"]]),
        "answers_with_citations": sum(1 for r in records if r["citations"]),
        "invalid_citations": sum(len(r["invalid_citations"]) for r in records),
        "truncated_by_max_tokens": sum(1 for r in records if r["finish_reason"] == "length"),
        "models_returned": sorted({r["model"] for r in records if r["model"]}),
    }


def run_level2(
    config: Mapping[str, Any],
    papers: Sequence[QasperPaper] | None = None,
    *,
    results_root: str | Path = "results",
    api_key: str | None = None,
    api_client: Any = None,
    llm_cache: LLMCache | None = None,
    embedder: Any = None,
    cache: EmbeddingCache | None = None,
    counter: TokenCounter | None = None,
    progress: bool = False,
) -> Path:
    """Run one Level 2 configuration and return its run directory.

    ``api_client`` replaces the ``openai`` client inside :class:`DeepSeekClient`
    (tests pass a fake). Without an API key the run stops before any question.
    """
    cfg = resolve_level2_config(config)
    gen = cfg["generation"]
    client = DeepSeekClient(
        api_key, model=gen["model"], base_url=gen["base_url"], params=gen["params"],
        cache=llm_cache if llm_cache is not None else LLMCache(),
        max_attempts=gen["max_attempts"], client=api_client,
    )
    started = time.perf_counter()
    if papers is None:
        from sarag.qasper import load_split

        papers = load_split(cfg["split"])
    selected = select_questions(papers, cfg["questions"]["limit"], cfg["questions"]["seed"])

    counter = counter or default_counter()
    retriever = None
    if gen["mode"] == "retrieval":
        method, strategy = cfg["retrieval"]["method"], cfg["chunking"]["strategy"]
        if (method == "dense" or strategy == "SEM") and embedder is None:
            from sarag.embedding import default_embedder

            embedder = default_embedder()
        if method == "dense":
            retriever = make_retriever(method, embedder=embedder, cache=cache or EmbeddingCache())
        else:
            retriever = make_retriever(method)

    run_dir = create_run_dir(cfg, results_root)
    prepared = _prepare(selected, cfg, retriever, embedder, counter)

    outcomes: dict[int, Any] = {}
    executor = ThreadPoolExecutor(max_workers=gen["concurrency"])
    try:
        futures = {
            executor.submit(generate_answer, client, question.text, blocks, gen["mode"]): i
            for i, (_, question, blocks, _) in enumerate(prepared)
        }
        done = as_completed(futures)
        if progress:
            from tqdm import tqdm

            done = tqdm(done, total=len(futures), desc=cfg.get("name", "level2"), unit="q")
        for future in done:
            try:
                outcomes[futures[future]] = future.result()
            except LLMCallError as exc:
                outcomes[futures[future]] = exc
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    records = [_record(*item, outcomes[i]) for i, item in enumerate(prepared)]
    with (run_dir / PER_QUESTION_FILENAME).open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "run_id": run_dir.name,
        "split": cfg["split"],
        "mode": gen["mode"],
        "strategy": cfg.get("chunking", {}).get("strategy"),
        "params": cfg.get("chunking", {}).get("params"),
        "method": cfg.get("retrieval", {}).get("method"),
        "budget": cfg.get("retrieval", {}).get("budget"),
        "prompt_version": gen["prompt_version"],
        "model": gen["model"],
        **summarise(records),
        "api_calls": client.api_calls,
        "llm_cache": {"hits": client.cache.hits, "misses": client.cache.misses},
        "seconds": round(time.perf_counter() - started, 1),
    }
    if retriever is not None and getattr(retriever, "cache", None) is not None:
        used = retriever.cache
        summary["embedding_cache"] = {"hits": used.hits, "misses": used.misses,
                                      "embedded": used.computed}
    (run_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return run_dir
