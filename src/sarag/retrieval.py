"""Per-document retrieval under a token budget or top-k (design D4, retrieval spec).

A retriever turns the chunks of *one* document into an index; the index ranks
those chunks for a question. Two methods share this interface:

* ``dense``: bge embeddings of ``chunk.embed_text`` and the question (with the
  bge query instruction), ranked by cosine similarity. Chunk embeddings can be
  cached on disk (:class:`sarag.cache.EmbeddingCache`).
* ``bm25``: BM25 (Okapi) over lower-cased word tokens of ``chunk.embed_text``.

Rankings are sorted by descending score; ties are broken by document order
(``chunk.index``). The ranking is then cut either by a token budget
(:func:`pack_budget`, the primary setting) or by a chunk count (:func:`top_k`).

The budget counts content tokens (``chunk.n_tokens``, the bge tokenizer without
special tokens). A heading prefix is not content and is not counted.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from sarag.cache import EmbeddingCache
from sarag.chunking import JOIN, Chunk, Span
from sarag.tokens import TokenCounter, default_counter

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
"""Query instruction recommended for bge-en-v1.5 (short query, passage retrieval)."""

Encoder = Callable[[Sequence[str]], np.ndarray]


class RetrievalError(ValueError):
    """Base class for retrieval configuration errors."""


class UnknownMethodError(RetrievalError):
    pass


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    rank: int
    """1-based position in the full ranking."""
    truncated: bool = False
    """True for the last chunk of a budget result if it was cut to fit the budget."""


class Index(Protocol):
    method: str
    doc_id: str | None
    chunks: tuple[Chunk, ...]

    def rank(self, question: str) -> tuple[ScoredChunk, ...]: ...


class Retriever(Protocol):
    method: str

    def index(
        self, chunks: Sequence[Chunk], params: Mapping[str, Any] | None = None
    ) -> Index: ...


# --- shared helpers -------------------------------------------------------------


def _prepare(chunks: Sequence[Chunk]) -> tuple[tuple[Chunk, ...], str | None]:
    """Chunks in document order, checked to come from one document and one strategy."""
    chunks = tuple(sorted(chunks, key=lambda c: c.index))
    doc_ids = {c.doc_id for c in chunks}
    if len(doc_ids) > 1:
        raise RetrievalError(f"An index covers one document, got chunks of {sorted(doc_ids)}")
    strategies = {c.strategy for c in chunks}
    if len(strategies) > 1:
        raise RetrievalError(f"An index covers one strategy, got {sorted(strategies)}")
    if len({c.index for c in chunks}) != len(chunks):
        raise RetrievalError("Chunk indices must be unique within an index")
    return chunks, (chunks[0].doc_id if chunks else None)


def rank_by_score(chunks: Sequence[Chunk], scores: Sequence[float]) -> tuple[ScoredChunk, ...]:
    """Chunks by descending score, ties in document order, with 1-based ranks."""
    scores = [float(s) for s in scores]
    if len(scores) != len(chunks):
        raise ValueError(f"{len(scores)} scores for {len(chunks)} chunks")
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i].index))
    return tuple(
        ScoredChunk(chunks[i], scores[i], rank) for rank, i in enumerate(order, start=1)
    )


def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(norms == 0.0, 1.0, norms)


# --- dense ----------------------------------------------------------------------


class DenseIndex:
    method = "dense"

    def __init__(
        self,
        chunks: tuple[Chunk, ...],
        doc_id: str | None,
        vectors: np.ndarray,
        encode_query: Callable[[str], np.ndarray],
    ) -> None:
        self.chunks = chunks
        self.doc_id = doc_id
        self._vectors = _normalise_rows(vectors) if chunks else np.zeros((0, 0))
        self._encode_query = encode_query

    def rank(self, question: str) -> tuple[ScoredChunk, ...]:
        if not self.chunks:
            return ()
        query = _normalise_rows(self._encode_query(question))
        return rank_by_score(self.chunks, self._vectors @ query)


class DenseRetriever:
    """bge dense retrieval. ``embedder`` defaults to the shared pinned bge model.

    With a ``cache``, chunk embeddings are read from and written to disk; the
    strategy parameters must then be given to :meth:`index`, since they are part
    of the cache key.
    """

    method = "dense"

    def __init__(
        self,
        embedder: Encoder | None = None,
        cache: EmbeddingCache | None = None,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
    ) -> None:
        self._embedder = embedder
        self.cache = cache
        self.query_instruction = query_instruction

    @property
    def embedder(self) -> Encoder:
        if self._embedder is None:
            from sarag.embedding import default_embedder

            self._embedder = default_embedder()
        return self._embedder

    def encode_query(self, question: str) -> np.ndarray:
        return np.asarray(self.embedder([self.query_instruction + question]))[0]

    def index(self, chunks: Sequence[Chunk], params: Mapping[str, Any] | None = None) -> DenseIndex:
        chunks, doc_id = _prepare(chunks)
        texts = [c.embed_text for c in chunks]
        if not chunks:
            vectors = np.zeros((0, 0), dtype=np.float32)
        elif self.cache is not None:
            if params is None:
                raise RetrievalError("Strategy params are needed to use the embedding cache")
            vectors = self.cache.get_or_compute(
                chunks[0].strategy, params, doc_id, texts, self.embedder
            )
        else:
            vectors = np.asarray(self.embedder(texts), dtype=np.float32)
        return DenseIndex(chunks, doc_id, vectors, self.encode_query)


# --- BM25 -----------------------------------------------------------------------

_WORD = re.compile(r"\w+")


def bm25_tokens(text: str) -> list[str]:
    """Lower-cased word tokens."""
    return _WORD.findall(text.lower())


class BM25Index:
    method = "bm25"

    def __init__(self, chunks: tuple[Chunk, ...], doc_id: str | None, k1: float, b: float,
                 epsilon: float) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.doc_id = doc_id
        corpus = [bm25_tokens(c.embed_text) for c in chunks]
        # BM25Okapi divides by the mean document length, so an all-empty corpus has no model.
        self._bm25 = BM25Okapi(corpus, k1=k1, b=b, epsilon=epsilon) if any(corpus) else None

    def rank(self, question: str) -> tuple[ScoredChunk, ...]:
        if not self.chunks:
            return ()
        if self._bm25 is None:
            scores = np.zeros(len(self.chunks))
        else:
            scores = self._bm25.get_scores(bm25_tokens(question))
        return rank_by_score(self.chunks, scores)


class BM25Retriever:
    """BM25 (Okapi) with the ``rank_bm25`` defaults."""

    method = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25) -> None:
        self.k1, self.b, self.epsilon = k1, b, epsilon

    def index(self, chunks: Sequence[Chunk], params: Mapping[str, Any] | None = None) -> BM25Index:
        chunks, doc_id = _prepare(chunks)
        return BM25Index(chunks, doc_id, self.k1, self.b, self.epsilon)


METHODS: dict[str, type] = {"dense": DenseRetriever, "bm25": BM25Retriever}


def make_retriever(method: str, **kwargs: Any) -> Retriever:
    """The retriever for a configured method (``dense`` or ``bm25``)."""
    try:
        cls = METHODS[method]
    except (KeyError, TypeError):
        raise UnknownMethodError(
            f"Unknown retrieval method {method!r}; valid methods: {', '.join(METHODS)}"
        ) from None
    return cls(**kwargs)


# --- cutting the ranking: top-k and token budget ---------------------------------


def _check_positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RetrievalError(f"{name} must be a positive integer, got {value!r}")


def top_k(ranked: Sequence[ScoredChunk], k: int) -> tuple[ScoredChunk, ...]:
    """The ``k`` highest-ranked chunks, untruncated."""
    _check_positive_int("k", k)
    return tuple(ranked[:k])


def truncate_chunk(chunk: Chunk, n_tokens: int, counter: TokenCounter | None = None) -> Chunk:
    """``chunk`` cut to its first ``n_tokens`` content tokens, with provenance cut to match.

    The cut is at the end of the ``n_tokens``-th token of the original tokenisation,
    and ``n_tokens`` is recorded as the chunk's length. (If the cut falls inside a
    word, re-tokenising the shorter text alone can give a slightly different count;
    the budget is defined on the original tokens.) The id, prefix and rank-related
    fields are unchanged, so the result still identifies the source chunk.
    """
    counter = counter or default_counter()
    offsets = counter.offsets(chunk.text)
    if len(offsets) != chunk.n_tokens:
        raise AssertionError(f"{chunk.id}: n_tokens {chunk.n_tokens} != {len(offsets)} tokens")
    if not 1 <= n_tokens <= chunk.n_tokens:
        raise ValueError(f"Cannot truncate {chunk.id} to {n_tokens} of {chunk.n_tokens} tokens")
    if n_tokens == chunk.n_tokens:
        return chunk
    end = offsets[n_tokens - 1][1]
    return dataclasses.replace(
        chunk,
        text=chunk.text[:end],
        provenance=_cut_provenance(chunk.provenance, end),
        n_tokens=n_tokens,
    )


def _cut_provenance(provenance: Sequence[Span], end: int) -> tuple[Span, ...]:
    """Spans covering the first ``end`` characters of the joined provenance text."""
    spans: list[Span] = []
    position = 0
    for span in provenance:
        if position >= end:
            break
        length = span.end - span.start
        take = min(length, end - position)
        spans.append(dataclasses.replace(span, end=span.start + take))
        position += length + len(JOIN)
    joined = sum(s.end - s.start for s in spans) + len(JOIN) * (len(spans) - 1)
    if joined != end:  # a cut inside a separator would break "provenance reproduces text"
        raise AssertionError(f"Truncation at {end} does not fall inside a provenance span")
    return tuple(spans)


def pack_budget(
    ranked: Sequence[ScoredChunk], budget: int, counter: TokenCounter | None = None
) -> tuple[ScoredChunk, ...]:
    """Chunks in rank order until their content reaches ``budget`` tokens.

    The last chunk is truncated so the total is exactly ``budget``. If every chunk
    fits, all are returned and the total is below the budget.
    """
    _check_positive_int("budget", budget)
    packed: list[ScoredChunk] = []
    remaining = budget
    for item in ranked:
        if remaining == 0:
            break
        if item.chunk.n_tokens <= remaining:
            packed.append(item)
            remaining -= item.chunk.n_tokens
        else:
            cut = truncate_chunk(item.chunk, remaining, counter)
            packed.append(dataclasses.replace(item, chunk=cut, truncated=True))
            remaining = 0
    return tuple(packed)


def total_tokens(results: Sequence[ScoredChunk]) -> int:
    return sum(item.chunk.n_tokens for item in results)


def retrieve(
    index: Index,
    question: str,
    *,
    budget: int | None = None,
    k: int | None = None,
    counter: TokenCounter | None = None,
) -> tuple[ScoredChunk, ...]:
    """Rank ``index`` for ``question`` and cut by ``budget`` tokens or by ``k`` chunks."""
    if (budget is None) == (k is None):
        raise RetrievalError("Give exactly one of budget or k")
    ranked = index.rank(question)
    return pack_budget(ranked, budget, counter) if budget is not None else top_k(ranked, k)
