"""Single-paper question answering for the application (design D11, paper-qa-app spec).

This module holds everything the Streamlit app does except drawing the page, so
the app uses exactly the evaluated pipeline and the logic can be tested without
a browser:

    PDF bytes -> parse (Docling, D9, cached by file hash)
              -> chunk with the chosen strategy (default ``SEC+H``, target 128)
              -> embed (bge, cached by strategy, params and document)
              -> question -> dense retrieval packed to a token budget (default 1000)
              -> DeepSeek answer with ``[n]`` citations (prompt version 2, frozen)

The strategy parameters are the tuned values frozen in
``experiments/configs/final/`` (task 8.1); ``tests/test_paper_qa.py`` checks
that they match those configs.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sarag.chunking import Chunk, chunk_document, resolve_params
from sarag.document import Document
from sarag.generation import (
    _MARKER,
    ContextBlock,
    GeneratedAnswer,
    _marker_numbers,
    blocks_from_chunks,
    chunk_section_names,
    display_section_name,
    generate_answer,
)
from sarag.parsing import ItemParser, ParsedCache, file_hash, parse_pdf
from sarag.retrieval import DenseIndex, DenseRetriever, ScoredChunk, pack_budget
from sarag.tokens import TokenCounter

STRATEGIES: tuple[str, ...] = ("SEC+H", "SEC", "P", "F", "SEM")
"""Selectable strategies, the default first."""
DEFAULT_STRATEGY = "SEC+H"
DEFAULT_BUDGET = 1000
BUDGET_CHOICES: tuple[int, ...] = (500, 1000, 2000)
"""Budgets evaluated in the Level 1 test matrix (task 8.2)."""

STRATEGY_PARAMS: dict[str, dict[str, Any]] = {
    "F": {"size": 128, "overlap": 0},
    "SEM": {"percentile": 70, "max_tokens": 510},
    "P": {"max_tokens": 510},
    "SEC": {"target": 128, "max_tokens": 510},
    "SEC+H": {"target": 128, "max_tokens": 510},
}
"""Tuned parameters (design D3, frozen in ``experiments/configs/final/``)."""

Encoder = Callable[[Sequence[str]], np.ndarray]


def strategy_params(strategy: str) -> dict[str, Any]:
    """The tuned, fully resolved parameters of ``strategy``."""
    return resolve_params(strategy, STRATEGY_PARAMS[strategy])


# --- paper ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LoadedPaper:
    document: Document
    filename: str
    digest: str
    """SHA-256 of the uploaded file."""

    @property
    def title(self) -> str:
        return self.document.title or self.filename

    @property
    def num_sections(self) -> int:
        """Detected sections, not counting an unnamed leading section (text before any heading)."""
        return sum(1 for s in self.document.sections if s.name.strip())


def load_paper(
    data: bytes,
    filename: str,
    *,
    cache: ParsedCache | None = None,
    parser: ItemParser | None = None,
) -> LoadedPaper:
    """Parse an uploaded PDF. Raises :class:`sarag.parsing.ParseError` with a readable message."""
    document = parse_pdf(data, mode="structured", filename=filename, cache=cache, parser=parser)
    return LoadedPaper(document, filename, file_hash(data))


# --- index ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PaperIndex:
    paper: LoadedPaper
    strategy: str
    params: dict[str, Any]
    chunks: tuple[Chunk, ...]
    index: DenseIndex


def build_index(
    paper: LoadedPaper,
    strategy: str,
    retriever: DenseRetriever,
    *,
    counter: TokenCounter | None = None,
    embedder: Encoder | None = None,
) -> PaperIndex:
    """Chunk ``paper`` with ``strategy`` (tuned params) and index the chunks for dense retrieval.

    ``embedder`` is only used by ``SEM`` for sentence embeddings; by default it is
    the retriever's embedder, so one model serves both.
    """
    params = strategy_params(strategy)
    if embedder is None and strategy == "SEM":
        embedder = retriever.embedder
    chunks = chunk_document(paper.document, strategy, params, counter=counter, embedder=embedder)
    return PaperIndex(paper, strategy, params, chunks, retriever.index(chunks, params))


# --- answers ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Evidence:
    """One retrieved chunk as shown under an answer."""

    number: int
    """Context block number (``[n]`` in the answer); equals the retrieval rank."""
    score: float
    section_names: tuple[str, ...]
    text: str
    """Paper content of the chunk as given to the model (cut if ``truncated``)."""
    prefix: str
    """``SEC+H`` heading prefix, empty for other strategies."""
    truncated: bool
    n_tokens: int

    @property
    def section_label(self) -> str:
        return "; ".join(self.section_names)


@dataclass(frozen=True, slots=True)
class PaperAnswer:
    question: str
    strategy: str
    budget: int
    answer: str
    """Answer with citation markers removed."""
    raw_answer: str
    """Model output, with its ``[n]`` markers."""
    cited: tuple[int, ...]
    """Valid cited block numbers in order of first appearance."""
    invalid: tuple[int, ...]
    evidence: tuple[Evidence, ...]
    """All retrieved chunks in rank order."""
    cached: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def cited_evidence(self) -> tuple[Evidence, ...]:
        by_number = {e.number: e for e in self.evidence}
        return tuple(by_number[n] for n in self.cited)

    def labelled_answer(self) -> str:
        """The raw answer with each valid marker labelled by its section, e.g. ``[1: Method]``."""
        labels = {e.number: e.section_label for e in self.evidence}

        def label(match: re.Match[str]) -> str:
            numbers = [n for n in _marker_numbers(match.group(1)) if n in labels]
            return "".join(f"[{n}: {labels[n]}]" for n in numbers)

        text = _MARKER.sub(label, self.raw_answer)
        return re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()


def _evidence(doc: Document, item: ScoredChunk, block: ContextBlock) -> Evidence:
    return Evidence(
        number=block.number,
        score=item.score,
        section_names=chunk_section_names(doc, item.chunk),
        text=item.chunk.text,
        prefix=item.chunk.prefix,
        truncated=item.truncated,
        n_tokens=item.chunk.n_tokens,
    )


def ask(
    paper_index: PaperIndex,
    question: str,
    client: Any,
    *,
    budget: int = DEFAULT_BUDGET,
    counter: TokenCounter | None = None,
) -> PaperAnswer:
    """Retrieve within ``budget`` tokens and answer ``question`` with citations.

    ``client`` is a :class:`sarag.llm.DeepSeekClient`; its errors propagate.
    """
    question = question.strip()
    if not question:
        raise ValueError("The question is empty")
    doc = paper_index.paper.document
    retrieved = pack_budget(paper_index.index.rank(question), budget, counter)
    blocks = blocks_from_chunks(doc, retrieved)
    generated: GeneratedAnswer = generate_answer(client, question, blocks, mode="retrieval")
    parsed = generated.answer
    return PaperAnswer(
        question=question,
        strategy=paper_index.strategy,
        budget=budget,
        answer=parsed.text,
        raw_answer=parsed.raw,
        cited=tuple(c.number for c in parsed.citations),
        invalid=parsed.invalid,
        evidence=tuple(_evidence(doc, r, b) for r, b in zip(retrieved, blocks, strict=True)),
        cached=generated.cached,
        meta={"model": generated.model, "finish_reason": generated.finish_reason,
              "usage": generated.usage},
    )


def section_overview(paper: LoadedPaper) -> list[tuple[str, int]]:
    """``(display name, paragraph count)`` per section, for the paper summary."""
    return [(display_section_name(s.name), len(s.paragraphs)) for s in paper.document.sections]


__all__ = [
    "BUDGET_CHOICES",
    "DEFAULT_BUDGET",
    "DEFAULT_STRATEGY",
    "STRATEGIES",
    "STRATEGY_PARAMS",
    "Evidence",
    "LoadedPaper",
    "PaperAnswer",
    "PaperIndex",
    "ask",
    "build_index",
    "load_paper",
    "section_overview",
    "strategy_params",
]
