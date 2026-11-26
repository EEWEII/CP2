"""Level 1 runs: chunk, retrieve and score evidence coverage on a QASPER split (design D8).

A run is configured by a YAML file such as::

    name: l1-SEC+H-dense-B1000
    split: validation
    tuning: false
    chunking:
      strategy: SEC+H
      params: {target: 256}
    retrieval:
      method: dense
      budget: 1000
      top_k: [1, 3, 5]
    evaluation:
      tau: 0.5
      thresholds: [0.3, 0.5, 0.8]
      min_match: 3

Missing optional values get the defaults shown. The run directory holds:

* ``config.yaml``: the resolved config (strategy defaults filled in) and run metadata;
* ``per_question.jsonl``: one record per question, evaluated or excluded, with the
  retrieved chunks and the matching blocks of every evidence entry in every chunk;
* ``summary.json``: counts, exclusions, and mean metrics for the budget cut and
  each top-k cut, at ``tau`` and at every sensitivity threshold.
"""

from __future__ import annotations

import copy
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sarag.cache import DEFAULT_MODEL_ID, EmbeddingCache
from sarag.chunking import ChunkingError, chunk_document, resolve_params
from sarag.config import ConfigError, create_run_dir
from sarag.evaluation import (
    DEFAULT_MIN_MATCH,
    DEFAULT_TAU,
    DEFAULT_THRESHOLDS,
    EXCLUSIONS,
    metrics_at,
    record_metrics,
    score_evidence,
    select_evidence,
)
from sarag.qasper import PARQUET_REVISION, SPLITS, QasperPaper
from sarag.retrieval import RetrievalError, ScoredChunk, make_retriever, pack_budget, top_k
from sarag.tokens import TokenCounter, default_counter

PER_QUESTION_FILENAME = "per_question.jsonl"
SUMMARY_FILENAME = "summary.json"

_TOP_LEVEL_KEYS = {"name", "level", "split", "tuning", "chunking", "retrieval", "evaluation",
                   "max_papers", "notes"}


def check_split_discipline(config: Mapping[str, Any]) -> None:
    """Tuning runs are only allowed on the validation split (qasper-evaluation spec)."""
    if config.get("tuning") and config.get("split") != "validation":
        raise ConfigError(
            f"Tuning runs are only allowed on the validation split, not {config.get('split')!r}"
        )


def resolve_chunking(chunking: Mapping[str, Any] | None) -> dict[str, Any]:
    """The ``chunking`` block with the strategy's default parameters filled in."""
    chunking = dict(chunking or {})
    if "strategy" not in chunking:
        raise ConfigError("chunking.strategy is required")
    try:
        chunking["params"] = resolve_params(chunking["strategy"], chunking.get("params"))
    except ChunkingError as exc:
        raise ConfigError(str(exc)) from exc
    return chunking


def resolve_retrieval(retrieval: Mapping[str, Any] | None, *, with_top_k: bool) -> dict[str, Any]:
    """The ``retrieval`` block, validated; ``top_k`` cuts only when ``with_top_k``."""
    retrieval = dict(retrieval or {})
    retrieval.setdefault("method", "dense")
    if retrieval["method"] not in ("dense", "bm25"):
        raise ConfigError(f"retrieval.method must be dense or bm25, got {retrieval['method']!r}")
    budget = retrieval.get("budget")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ConfigError(f"retrieval.budget must be a positive integer, got {budget!r}")
    if with_top_k:
        ks = retrieval.setdefault("top_k", [1, 3, 5])
        if not isinstance(ks, list) or not all(
            isinstance(k, int) and not isinstance(k, bool) and k >= 1 for k in ks
        ):
            raise ConfigError(f"retrieval.top_k must be a list of positive integers, got {ks!r}")
        retrieval["top_k"] = sorted(set(ks))
    elif "top_k" in retrieval:
        raise ConfigError("retrieval.top_k is not used here; only the budget cut is")
    if retrieval["method"] == "dense":
        retrieval.setdefault("embedding_model", DEFAULT_MODEL_ID)
    return retrieval


def resolve_level1_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a Level 1 config and fill in defaults (strategy params included)."""
    cfg = copy.deepcopy(dict(config))
    unknown = sorted(set(cfg) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(f"Unknown config key(s) {unknown}")
    cfg.setdefault("level", 1)
    if cfg["level"] != 1:
        raise ConfigError(f"Expected a Level 1 config, got level {cfg['level']!r}")
    if cfg.get("split") not in SPLITS:
        raise ConfigError(f"split must be one of {SPLITS}, got {cfg.get('split')!r}")
    cfg["tuning"] = bool(cfg.get("tuning", False))
    check_split_discipline(cfg)

    cfg["chunking"] = resolve_chunking(cfg.get("chunking"))
    cfg["retrieval"] = resolve_retrieval(cfg.get("retrieval"), with_top_k=True)

    evaluation = dict(cfg.get("evaluation") or {})
    evaluation.setdefault("tau", DEFAULT_TAU)
    evaluation.setdefault("thresholds", list(DEFAULT_THRESHOLDS))
    evaluation.setdefault("min_match", DEFAULT_MIN_MATCH)
    for t in [evaluation["tau"], *evaluation["thresholds"]]:
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 < t <= 1:
            raise ConfigError(f"Coverage thresholds must be in (0, 1], got {t!r}")
    mm = evaluation["min_match"]
    if isinstance(mm, bool) or not isinstance(mm, int) or mm < 1:
        raise ConfigError(f"evaluation.min_match must be a positive integer, got {mm!r}")
    cfg["evaluation"] = evaluation

    max_papers = cfg.get("max_papers")
    if max_papers is not None and (isinstance(max_papers, bool) or not isinstance(max_papers, int)
                                   or max_papers < 1):
        raise ConfigError(f"max_papers must be a positive integer, got {max_papers!r}")
    cfg["data"] = {"dataset": "allenai/qasper", "revision": PARQUET_REVISION}
    return cfg


def _chunk_record(item: ScoredChunk) -> dict[str, Any]:
    c = item.chunk
    return {
        "chunk_id": c.id,
        "rank": item.rank,
        "score": item.score,
        "n_tokens": c.n_tokens,
        "truncated": item.truncated,
        "sections": list(c.section_indices),
    }


def evaluate_paper(
    paper: QasperPaper,
    index: Any,
    cfg: Mapping[str, Any],
    counter: TokenCounter,
) -> list[dict[str, Any]]:
    """Per-question records for one paper, given its retrieval index."""
    retrieval, evaluation = cfg["retrieval"], cfg["evaluation"]
    ks, tau, min_match = retrieval["top_k"], evaluation["tau"], evaluation["min_match"]
    records = []
    for question in paper.questions:
        selected = select_evidence(question, paper.document)
        record: dict[str, Any] = {
            "question_id": question.id,
            "paper_id": paper.document.id,
            "question": question.text,
            "exclusion": selected.exclusion,
            "removed_heading_evidence": selected.removed_headings,
        }
        if selected.exclusion is not None:
            records.append(record)
            continue
        ranked = index.rank(question.text)
        budget_cut = pack_budget(ranked, retrieval["budget"], counter)
        top_cut = top_k(ranked, max(ks)) if ks else ()
        budget_texts = [r.chunk.text for r in budget_cut]  # content only, never the prefix
        top_texts = [r.chunk.text for r in top_cut]
        record["top_k"] = ks
        record["retrieved"] = {
            "budget": [_chunk_record(r) for r in budget_cut],
            "top_k": [_chunk_record(r) for r in top_cut],
        }
        record["retrieved_tokens"] = sum(r.chunk.n_tokens for r in budget_cut)
        record["annotators"] = [
            {
                "annotation_id": a.annotation_id,
                "removed_heading_evidence": a.removed_headings,
                "evidence": list(a.evidence),
                "budget": score_evidence(a.evidence, budget_texts, min_match),
                "top_k": score_evidence(a.evidence, top_texts, min_match),
            }
            for a in selected.annotators
        ]
        record["metrics"] = record_metrics(record, tau)
        records.append(record)
    return records


def summarise(records: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]) -> dict[str, Any]:
    evaluated = [r for r in records if r["exclusion"] is None]
    exclusions = Counter(r["exclusion"] for r in records if r["exclusion"] is not None)
    evaluation = cfg["evaluation"]
    thresholds = sorted({evaluation["tau"], *evaluation["thresholds"]})
    return {
        "counts": {
            "papers": len({r["paper_id"] for r in records}),
            "questions": len(records),
            "evaluated": len(evaluated),
            "excluded": {reason: exclusions.get(reason, 0) for reason in EXCLUSIONS},
            "removed_heading_evidence": sum(r["removed_heading_evidence"] for r in records),
            "questions_with_removed_heading_evidence": sum(
                1 for r in records if r["removed_heading_evidence"] > 0
            ),
            "annotators_evaluated": sum(len(r["annotators"]) for r in evaluated),
            "evidence_entries": sum(len(a["evidence"]) for r in evaluated for a in r["annotators"]),
        },
        "mean_retrieved_tokens": (
            sum(r["retrieved_tokens"] for r in evaluated) / len(evaluated) if evaluated else 0.0
        ),
        "tau": evaluation["tau"],
        "metrics": metrics_at(records, evaluation["tau"]),
        "threshold_sensitivity": {str(t): metrics_at(records, t) for t in thresholds},
    }


def run_level1(
    config: Mapping[str, Any],
    papers: Sequence[QasperPaper] | None = None,
    *,
    results_root: str | Path = "results",
    embedder: Any = None,
    cache: EmbeddingCache | None = None,
    counter: TokenCounter | None = None,
    progress: bool = False,
) -> Path:
    """Run one Level 1 configuration and return its run directory."""
    cfg = resolve_level1_config(config)
    started = time.perf_counter()
    if papers is None:
        from sarag.qasper import load_split

        papers = load_split(cfg["split"])
    if cfg.get("max_papers"):
        papers = papers[: cfg["max_papers"]]
    counter = counter or default_counter()
    strategy, params = cfg["chunking"]["strategy"], cfg["chunking"]["params"]
    method = cfg["retrieval"]["method"]

    needs_embedder = method == "dense" or strategy == "SEM"
    if needs_embedder and embedder is None:
        from sarag.embedding import default_embedder

        embedder = default_embedder()
    if method == "dense":
        retriever = make_retriever(method, embedder=embedder, cache=cache or EmbeddingCache())
    else:
        retriever = make_retriever(method)

    run_dir = create_run_dir(cfg, results_root)
    records: list[dict[str, Any]] = []
    n_chunks = chunk_tokens = 0
    iterator = papers
    if progress:
        from tqdm import tqdm

        iterator = tqdm(papers, desc=cfg.get("name", "level1"), unit="paper")
    for paper in iterator:
        chunks = chunk_document(paper.document, strategy, params, counter=counter, embedder=embedder)
        n_chunks += len(chunks)
        chunk_tokens += sum(c.n_tokens for c in chunks)
        try:
            index = retriever.index(chunks, params)
        except RetrievalError as exc:
            raise RetrievalError(f"{paper.document.id}: {exc}") from exc
        records.extend(evaluate_paper(paper, index, cfg, counter))

    with (run_dir / PER_QUESTION_FILENAME).open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "run_id": run_dir.name,
        "split": cfg["split"],
        "strategy": strategy,
        "params": params,
        "method": method,
        "budget": cfg["retrieval"]["budget"],
        "top_k": cfg["retrieval"]["top_k"],
        "min_match": cfg["evaluation"]["min_match"],
        **summarise(records, cfg),
        "chunks": {
            "total": n_chunks,
            "mean_tokens": chunk_tokens / n_chunks if n_chunks else 0.0,
        },
        "seconds": round(time.perf_counter() - started, 1),
    }
    if method == "dense":
        used = retriever.cache
        summary["embedding_cache"] = {"hits": used.hits, "misses": used.misses,
                                      "embedded": used.computed}
    (run_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return run_dir


def load_records(run_dir: str | Path) -> list[dict[str, Any]]:
    with (Path(run_dir) / PER_QUESTION_FILENAME).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
