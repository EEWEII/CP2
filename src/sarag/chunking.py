"""Chunking strategies with provenance (design D3, chunking spec).

Strategies are looked up by identifier (``F``, ``SEM``, ``P``, ``SEC``,
``SEC+H``) through :func:`chunk_document`. Every :class:`Chunk` records the
spans of the source document its content came from; joining the span texts
with :data:`JOIN` reproduces ``chunk.text`` exactly.

Two input views are used:

* **Structured** (``P``, ``SEC``, ``SEC+H``): sections and paragraphs.
* **Linearised** (``F``, ``SEM``): the document as naive PDF-to-text would give
  it. Each section heading is a plain line, followed by its paragraphs, and all
  blocks are joined with :data:`JOIN`. A nested heading such as
  ``Method ::: Encoder`` appears as its last part (``Encoder``), as it would in
  the PDF. The title is not part of the linearised text.

Lengths are content tokens of the embedding model's tokenizer
(:mod:`sarag.tokens`). ``max_tokens`` caps the *embedded* text, so for ``SEC``
and ``SEC+H`` the cap left for content in a section is ``max_tokens`` minus the
length of that section's ``SEC+H`` heading prefix. Both strategies use this
reduced cap, so they share chunk boundaries and ``SEC+H`` still fits the model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sarag.document import Document
from sarag.sentences import split_sentences
from sarag.tokens import MAX_CONTENT_TOKENS, TokenCounter, default_counter

JOIN = "\n\n"
"""Separator between blocks (headings, paragraphs) in chunk and linearised text."""

HEADING = -1
"""``Span.paragraph_index`` value for a span of a section heading (``Section.name``)."""

HEADING_SEPARATOR = " > "
NESTED_SECTION_MARKER = ":::"


class ChunkingError(ValueError):
    """Base class for chunking configuration errors."""


class UnknownStrategyError(ChunkingError):
    pass


class InvalidParamsError(ChunkingError):
    pass


@dataclass(frozen=True, slots=True)
class Span:
    """Characters ``[start, end)`` of one paragraph, or of a heading if ``paragraph_index == HEADING``."""

    section_index: int
    paragraph_index: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    doc_id: str
    strategy: str
    index: int
    text: str
    """Paper content only. Evidence coverage and the token budget use this text."""
    provenance: tuple[Span, ...]
    n_tokens: int
    """Content tokens of ``text``."""
    prefix: str = ""
    """Heading context (``SEC+H``). Embedded and shown, but not counted as content."""

    @property
    def embed_text(self) -> str:
        """Text given to the embedding model and shown to the generator."""
        return f"{self.prefix}\n{self.text}" if self.prefix else self.text

    @property
    def section_indices(self) -> tuple[int, ...]:
        """Sections the content comes from, in order of first appearance."""
        return tuple(dict.fromkeys(span.section_index for span in self.provenance))


# --- provenance helpers ---------------------------------------------------------


def span_text(doc: Document, span: Span) -> str:
    section = doc.sections[span.section_index]
    if span.paragraph_index == HEADING:
        source = section.name
    else:
        source = section.paragraphs[span.paragraph_index].text
    return source[span.start : span.end]


def provenance_text(doc: Document, provenance: Sequence[Span]) -> str:
    """The content text that ``provenance`` points to, blocks joined with :data:`JOIN`."""
    return JOIN.join(span_text(doc, span) for span in provenance)


def heading_line(section_name: str) -> tuple[int, int] | None:
    """Offsets in ``section_name`` of its last ``:::`` part, stripped; ``None`` if blank."""
    cut = section_name.rfind(NESTED_SECTION_MARKER)
    start = 0 if cut < 0 else cut + len(NESTED_SECTION_MARKER)
    end = len(section_name)
    while start < end and section_name[start].isspace():
        start += 1
    while end > start and section_name[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def heading_prefix(title: str, section_name: str) -> str:
    """``"<title> > <section>"``; nested names become ``"<title> > Method > Encoder"``."""
    parts = [title.strip()] if title.strip() else []
    parts += [p.strip() for p in section_name.split(NESTED_SECTION_MARKER) if p.strip()]
    return HEADING_SEPARATOR.join(parts)


# --- linearised view ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Block:
    start: int  # offset in the linearised text
    length: int
    section_index: int
    paragraph_index: int
    source_start: int  # offset in the source string (heading or paragraph)

    @property
    def end(self) -> int:
        return self.start + self.length


@dataclass(frozen=True, slots=True)
class LinearText:
    text: str
    blocks: tuple[_Block, ...]

    def provenance(self, start: int, end: int) -> tuple[Span, ...]:
        """Source spans of the linearised characters ``[start, end)``."""
        spans = []
        for block in self.blocks:
            if block.start < end and block.end > start:
                offset = block.source_start - block.start
                spans.append(
                    Span(
                        block.section_index,
                        block.paragraph_index,
                        max(start, block.start) + offset,
                        min(end, block.end) + offset,
                    )
                )
        return tuple(spans)


def linearise(doc: Document) -> LinearText:
    """Headings as plain lines followed by their paragraphs; whitespace-only blocks skipped."""
    pieces: list[str] = []
    blocks: list[_Block] = []
    position = 0

    def add(section_index: int, paragraph_index: int, source_start: int, text: str) -> None:
        nonlocal position
        if pieces:
            position += len(JOIN)
        blocks.append(_Block(position, len(text), section_index, paragraph_index, source_start))
        pieces.append(text)
        position += len(text)

    for section in doc.sections:
        line = heading_line(section.name)
        if line is not None:
            add(section.index, HEADING, line[0], section.name[line[0] : line[1]])
        for paragraph in section.paragraphs:
            if paragraph.text.strip():
                add(section.index, paragraph.index, 0, paragraph.text)
    return LinearText(JOIN.join(pieces), tuple(blocks))


# --- length-capped splitting ----------------------------------------------------

_Piece = tuple[int, int, int]  # (start, end, n_tokens)


def _sentence_units(text: str, start: int, end: int, cap: int, counter: TokenCounter) -> list[_Piece]:
    """``text[start:end]`` (one sentence) as one unit, or as token windows if it exceeds ``cap``."""
    n = counter.count(text[start:end])
    if n <= cap:
        return [(start, end, n)]
    offsets = counter.offsets(text[start:end])
    units: list[_Piece] = []
    i = 0
    while i < len(offsets):
        j = min(i + cap, len(offsets))
        while True:  # a window cut mid-word can re-tokenise longer; shrink until it fits
            a, b = start + offsets[i][0], start + offsets[j - 1][1]
            m = counter.count(text[a:b])
            if m <= cap or j == i + 1:
                break
            j -= 1
        units.append((a, b, m))
        i = j
    return units


def _pack(units: Sequence[_Piece], cap: int) -> list[_Piece]:
    """Greedily merge consecutive units into pieces of at most ``cap`` tokens."""
    pieces: list[_Piece] = []
    for start, end, n in units:
        if pieces and pieces[-1][2] + n <= cap:
            first, _, total = pieces[-1]
            pieces[-1] = (first, end, total + n)
        else:
            pieces.append((start, end, n))
    return pieces


def split_paragraph(text: str, cap: int, counter: TokenCounter) -> list[_Piece]:
    """The whole paragraph if it fits ``cap``, else sentence-bounded pieces that each fit.

    A whole paragraph keeps its verbatim span ``(0, len(text))``. A sentence longer
    than ``cap`` on its own is cut into token windows.
    """
    n = counter.count(text)
    if n <= cap:
        return [(0, len(text), n)]
    units: list[_Piece] = []
    for start, end in split_sentences(text):
        units.extend(_sentence_units(text, start, end, cap, counter))
    return _pack(units, cap)


# --- strategies -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Draft:
    text: str
    provenance: tuple[Span, ...]
    prefix: str = ""


@dataclass(frozen=True, slots=True)
class _Context:
    counter: TokenCounter
    embedder: Callable[[Sequence[str]], np.ndarray] | None


def fixed_windows(n_tokens: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Token windows ``[start, end)`` of ``size`` with ``overlap``; the last may be shorter."""
    windows: list[tuple[int, int]] = []
    start = 0
    while start < n_tokens:
        end = min(start + size, n_tokens)
        windows.append((start, end))
        if end == n_tokens:
            break
        start += size - overlap
    return windows


def _fixed(doc: Document, params: Mapping[str, Any], ctx: _Context) -> list[_Draft]:
    lin = linearise(doc)
    offsets = ctx.counter.offsets(lin.text)
    drafts = []
    for first, last in fixed_windows(len(offsets), params["size"], params["overlap"]):
        start, end = offsets[first][0], offsets[last - 1][1]
        drafts.append(_Draft(lin.text[start:end], lin.provenance(start, end)))
    return drafts


def _paragraph(doc: Document, params: Mapping[str, Any], ctx: _Context) -> list[_Draft]:
    drafts = []
    for section in doc.sections:
        for paragraph in section.paragraphs:
            if not paragraph.text.strip():
                continue
            for start, end, _ in split_paragraph(paragraph.text, params["max_tokens"], ctx.counter):
                span = Span(section.index, paragraph.index, start, end)
                drafts.append(_Draft(paragraph.text[start:end], (span,)))
    return drafts


def _section_drafts(
    doc: Document, params: Mapping[str, Any], ctx: _Context, with_heading: bool
) -> list[_Draft]:
    drafts = []
    for section in doc.sections:
        prefix = heading_prefix(doc.title, section.name)
        cap = params["max_tokens"] - ctx.counter.count(prefix)
        if cap < 1:
            raise InvalidParamsError(
                f"Heading prefix of section {section.index} in {doc.id} leaves no room under "
                f"max_tokens={params['max_tokens']}"
            )
        target = min(params["target"], cap)

        units: list[tuple[int, int, int, int]] = []  # (paragraph index, start, end, n_tokens)
        for paragraph in section.paragraphs:
            if paragraph.text.strip():
                for start, end, n in split_paragraph(paragraph.text, cap, ctx.counter):
                    units.append((paragraph.index, start, end, n))

        # Merge whole units until adding the next one would exceed the target.
        groups: list[list[tuple[int, int, int, int]]] = []
        size = 0
        for unit in units:
            if not groups or size + unit[3] > target:
                groups.append([])
                size = 0
            groups[-1].append(unit)
            size += unit[3]

        for group in groups:
            provenance = tuple(Span(section.index, p, s, e) for p, s, e, _ in group)
            text = JOIN.join(section.paragraphs[p].text[s:e] for p, s, e, _ in group)
            drafts.append(_Draft(text, provenance, prefix if with_heading else ""))
    return drafts


def _section(doc: Document, params: Mapping[str, Any], ctx: _Context) -> list[_Draft]:
    return _section_drafts(doc, params, ctx, with_heading=False)


def _section_heading(doc: Document, params: Mapping[str, Any], ctx: _Context) -> list[_Draft]:
    return _section_drafts(doc, params, ctx, with_heading=True)


def semantic_breaks(vectors: np.ndarray, percentile: float) -> np.ndarray:
    """Boolean mask over adjacent pairs: True where a ``SEM`` boundary goes after unit ``i``.

    The distance between neighbours is ``1 - cosine``. A boundary is placed where the
    distance is strictly above the given percentile of all distances in the document.
    """
    if len(vectors) < 2:
        return np.zeros(0, dtype=bool)
    v = np.asarray(vectors, dtype=np.float64)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    distances = 1.0 - np.sum(v[:-1] * v[1:], axis=1)
    return distances > np.percentile(distances, percentile)


def _semantic(doc: Document, params: Mapping[str, Any], ctx: _Context) -> list[_Draft]:
    if ctx.embedder is None:
        raise ChunkingError("Strategy SEM needs a sentence embedder")
    cap = params["max_tokens"]
    lin = linearise(doc)
    units: list[_Piece] = []  # sentences in linearised coordinates
    for block in lin.blocks:
        text = lin.text[block.start : block.end]
        for start, end in split_sentences(text):
            for a, b, n in _sentence_units(text, start, end, cap, ctx.counter):
                units.append((block.start + a, block.start + b, n))
    if not units:
        return []

    vectors = ctx.embedder([lin.text[a:b] for a, b, _ in units])
    breaks = semantic_breaks(vectors, params["percentile"])

    groups: list[_Piece] = []
    for i, (start, end, n) in enumerate(units):
        if groups and not breaks[i - 1] and groups[-1][2] + n <= cap:
            first, _, total = groups[-1]
            groups[-1] = (first, end, total + n)
        else:
            groups.append((start, end, n))
    return [_Draft(lin.text[a:b], lin.provenance(a, b)) for a, b, _ in groups]


# --- registry -------------------------------------------------------------------


def _check_int(params: Mapping[str, Any], name: str, low: int, high: int) -> None:
    value = params[name]
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise InvalidParamsError(f"{name} must be an integer in [{low}, {high}], got {value!r}")


def _validate_fixed(p: Mapping[str, Any]) -> None:
    _check_int(p, "size", 1, MAX_CONTENT_TOKENS)
    _check_int(p, "overlap", 0, p["size"] - 1)


def _validate_capped(p: Mapping[str, Any]) -> None:
    _check_int(p, "max_tokens", 1, MAX_CONTENT_TOKENS)


def _validate_section(p: Mapping[str, Any]) -> None:
    _validate_capped(p)
    _check_int(p, "target", 1, p["max_tokens"])


def _validate_semantic(p: Mapping[str, Any]) -> None:
    _validate_capped(p)
    value = p["percentile"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 100:
        raise InvalidParamsError(f"percentile must be a number in (0, 100), got {value!r}")


@dataclass(frozen=True, slots=True)
class Strategy:
    id: str
    defaults: Mapping[str, Any]
    build: Callable[[Document, Mapping[str, Any], _Context], list[_Draft]]
    validate: Callable[[Mapping[str, Any]], None]
    needs_embedder: bool = False


STRATEGIES: dict[str, Strategy] = {
    s.id: s
    for s in (
        Strategy("F", {"size": 256, "overlap": 50}, _fixed, _validate_fixed),
        Strategy(
            "SEM",
            {"percentile": 95, "max_tokens": MAX_CONTENT_TOKENS},
            _semantic,
            _validate_semantic,
            needs_embedder=True,
        ),
        Strategy("P", {"max_tokens": MAX_CONTENT_TOKENS}, _paragraph, _validate_capped),
        Strategy(
            "SEC", {"target": 256, "max_tokens": MAX_CONTENT_TOKENS}, _section, _validate_section
        ),
        Strategy(
            "SEC+H",
            {"target": 256, "max_tokens": MAX_CONTENT_TOKENS},
            _section_heading,
            _validate_section,
        ),
    )
}


def strategy_ids() -> tuple[str, ...]:
    return tuple(STRATEGIES)


def get_strategy(strategy: str) -> Strategy:
    try:
        return STRATEGIES[strategy]
    except (KeyError, TypeError):
        raise UnknownStrategyError(
            f"Unknown chunking strategy {strategy!r}; valid strategies: {', '.join(STRATEGIES)}"
        ) from None


def resolve_params(strategy: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Strategy defaults overridden by ``params``; unknown or invalid parameters are errors."""
    spec = get_strategy(strategy)
    params = dict(params or {})
    unknown = sorted(set(params) - set(spec.defaults))
    if unknown:
        raise InvalidParamsError(
            f"Unknown parameter(s) {unknown} for strategy {strategy}; "
            f"valid: {sorted(spec.defaults)}"
        )
    resolved = {**spec.defaults, **params}
    spec.validate(resolved)
    return resolved


def chunk_document(
    doc: Document,
    strategy: str,
    params: Mapping[str, Any] | None = None,
    *,
    counter: TokenCounter | None = None,
    embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> tuple[Chunk, ...]:
    """Chunk ``doc`` with the named strategy. The same inputs always give the same chunks.

    ``embedder`` is only used by ``SEM``; if omitted, the shared bge embedder is loaded.
    """
    spec = get_strategy(strategy)
    resolved = resolve_params(strategy, params)
    counter = counter or default_counter()
    if spec.needs_embedder and embedder is None:
        from sarag.embedding import default_embedder

        embedder = default_embedder()
    drafts = spec.build(doc, resolved, _Context(counter, embedder))

    counts = counter.count_batch([d.text for d in drafts])
    prefix_counts = counter.count_batch([d.prefix for d in drafts])
    chunks = []
    for index, (draft, n, n_prefix) in enumerate(zip(drafts, counts, prefix_counts, strict=True)):
        if n + n_prefix > MAX_CONTENT_TOKENS:  # invariant: embedded text fits the model
            raise AssertionError(
                f"{strategy} chunk {index} of {doc.id} has {n + n_prefix} embedded tokens"
            )
        chunks.append(
            Chunk(
                id=f"{doc.id}#{strategy}#{index}",
                doc_id=doc.id,
                strategy=strategy,
                index=index,
                text=draft.text,
                provenance=draft.provenance,
                n_tokens=n,
                prefix=draft.prefix,
            )
        )
    return tuple(chunks)
