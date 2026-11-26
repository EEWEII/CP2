"""Answer generation: prompts, reference modes, and citations (design D6, answer-generation spec).

**Modes.**

* ``retrieval``: the retrieved chunks, in rank order, are numbered context
  blocks ``[1]..[n]``. Each block is labelled with its section name(s) and shows
  the chunk's ``embed_text`` (so a `SEC+H` block includes its heading prefix).
* ``oracle``: the gold evidence paragraphs are the context blocks (the union of
  the answering annotators' textual evidence, ``FLOAT SELECTED`` and section
  heading entries removed, in document order).
* ``no-context``: only the question is given, no paper content.

All modes share one answer format contract (:data:`ANSWER_RULES`), so Answer F1
stays comparable between them.

**Citations.** The model cites blocks as ``[n]`` (``[1, 3]`` and ``[1-3]`` are
also understood). :func:`parse_answer` maps each valid number to its block's
chunk and provenance, drops numbers that match no block, and returns the
answer text with every marker removed, for scoring.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sarag.chunking import HEADING, HEADING_SEPARATOR, NESTED_SECTION_MARKER, Chunk, Span
from sarag.document import Document
from sarag.evaluation import is_heading_evidence, section_heading_names
from sarag.qasper import Question
from sarag.retrieval import ScoredChunk

MODES: tuple[str, ...] = ("retrieval", "oracle", "no-context")
UNANSWERABLE = "Unanswerable"
UNTITLED_SECTION = "(untitled section)"
UNKNOWN_SECTION = "(section not found)"

PROMPT_VERSION = 2
"""Bumped on every prompt change; recorded in run configs. Version 1 (one smoke test
only) made the model answer "Unanswerable" to yes/no questions whose context showed
that the paper does not do what is asked.

FROZEN at version 2 (2026-11-27) after the 50-question validation check of task 7.3
(design D6). Do not change the prompt texts below: test-split results depend on them.
The snapshot tests in ``tests/test_generation.py`` fail on any change."""

ANSWER_RULES = """\
Answer format:
1. If the question can be answered with yes or no, answer exactly "Yes" or "No". Answer \
"No" when the available information shows that the paper does not do or contain what the \
question asks about.
2. Answer exactly "Unanswerable" only when the available information does not answer the \
question at all.
3. Otherwise, give the shortest answer that fully answers the question: a word, a phrase, \
or a list, copied word for word where possible. If the answer is spread over several places, \
combine them. Do not write a full sentence when a phrase is enough, and do not explain."""

_CITATION_RULE = """\
4. After the answer, cite the context blocks that support it by their numbers in square \
brackets, for example: BERT and ELMo [1][3]. Do not cite anything for "Unanswerable"."""

SYSTEM_PROMPTS: dict[str, str] = {
    "retrieval": (
        "You answer questions about an NLP research paper. The only available information "
        "is the numbered context blocks from the paper given with the question; do not use "
        f"anything else.\n\n{ANSWER_RULES}\n{_CITATION_RULE}"
    ),
    "no-context": (
        "You answer questions about an NLP research paper. No text from the paper is given; "
        f"the only available information is what you already know.\n\n{ANSWER_RULES}"
    ),
}
SYSTEM_PROMPTS["oracle"] = SYSTEM_PROMPTS["retrieval"]

NO_CONTEXT_BLOCKS = "(No context blocks.)"


class GenerationError(ValueError):
    pass


# --- context blocks ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContextBlock:
    number: int
    """1-based block number, as cited by the model."""
    section_names: tuple[str, ...]
    """Display names of the sections the block's content comes from."""
    text: str
    """Text shown to the model."""
    provenance: tuple[Span, ...] = ()
    chunk_id: str | None = None
    """Source chunk (``None`` for oracle blocks)."""


def display_section_name(name: str) -> str:
    """``"Method:::Encoder"`` becomes ``"Method > Encoder"``; a blank name gets a placeholder."""
    parts = [p.strip() for p in name.split(NESTED_SECTION_MARKER) if p.strip()]
    return HEADING_SEPARATOR.join(parts) if parts else UNTITLED_SECTION


def chunk_section_names(doc: Document, chunk: Chunk) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(display_section_name(doc.sections[i].name) for i in chunk.section_indices)
    )


def blocks_from_chunks(
    doc: Document, retrieved: Sequence[ScoredChunk | Chunk]
) -> tuple[ContextBlock, ...]:
    """Context blocks for retrieved chunks, numbered in the given (rank) order."""
    blocks = []
    for number, item in enumerate(retrieved, start=1):
        chunk = item.chunk if isinstance(item, ScoredChunk) else item
        if chunk.doc_id != doc.id:
            raise GenerationError(f"Chunk {chunk.id} is not from document {doc.id}")
        blocks.append(
            ContextBlock(
                number=number,
                section_names=chunk_section_names(doc, chunk),
                text=chunk.embed_text,
                provenance=chunk.provenance,
                chunk_id=chunk.id,
            )
        )
    return tuple(blocks)


def oracle_evidence(question: Question, doc: Document) -> tuple[str, ...]:
    """Union of the answering annotators' textual, non-heading evidence (first occurrence kept)."""
    headings = section_heading_names(doc)
    evidence: dict[str, None] = {}
    for annotation in question.annotations:
        if annotation.unanswerable:
            continue
        for entry in annotation.textual_evidence:
            if entry.strip() and not is_heading_evidence(entry, headings):
                evidence.setdefault(entry, None)
    return tuple(evidence)


def locate_paragraph(doc: Document, text: str) -> Span | None:
    """Where ``text`` occurs in ``doc``: an exact paragraph first, else inside a paragraph."""
    needle = text.strip()
    if not needle:
        return None
    for paragraph in doc.paragraphs():
        if paragraph.text.strip() == needle:
            start = paragraph.text.find(needle)
            return Span(paragraph.section_index, paragraph.index, start, start + len(needle))
    for paragraph in doc.paragraphs():
        start = paragraph.text.find(needle)
        if start >= 0:
            return Span(paragraph.section_index, paragraph.index, start, start + len(needle))
    return None


def oracle_blocks(question: Question, doc: Document) -> tuple[ContextBlock, ...]:
    """Gold evidence as context blocks: located paragraphs in document order, then the rest."""
    located: list[tuple[tuple[int, int, int], str, Span | None]] = []
    unlocated: list[tuple[str, Span | None]] = []
    for entry in oracle_evidence(question, doc):
        span = locate_paragraph(doc, entry)
        if span is None:
            unlocated.append((entry, None))
        else:
            located.append(((span.section_index, span.paragraph_index, span.start), entry, span))
    ordered = [(entry, span) for _, entry, span in sorted(located, key=lambda x: x[0])] + unlocated
    blocks = []
    for number, (entry, span) in enumerate(ordered, start=1):
        if span is None:
            names: tuple[str, ...] = (UNKNOWN_SECTION,)
        else:
            names = (display_section_name(doc.sections[span.section_index].name),)
        blocks.append(
            ContextBlock(number, names, entry.strip(), (span,) if span is not None else ())
        )
    return tuple(blocks)


# --- prompts ----------------------------------------------------------------------


def render_block(block: ContextBlock) -> str:
    return f"[{block.number}] Section: {'; '.join(block.section_names)}\n{block.text}"


def build_messages(
    question: str, blocks: Sequence[ContextBlock] = (), mode: str = "retrieval"
) -> list[dict[str, str]]:
    """Chat messages for one question: the system prompt, then the context and question."""
    if mode not in MODES:
        raise GenerationError(f"Unknown generation mode {mode!r}; expected one of {MODES}")
    question = question.strip()
    if mode == "no-context":
        if blocks:
            raise GenerationError("no-context mode takes no context blocks")
        user = f"Question: {question}"
    else:
        for position, block in enumerate(blocks, start=1):
            if block.number != position:
                raise GenerationError(f"Block at position {position} is numbered {block.number}")
        context = "\n\n".join(render_block(b) for b in blocks) if blocks else NO_CONTEXT_BLOCKS
        user = f"Context:\n\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[mode]},
        {"role": "user", "content": user},
    ]


def render_messages(messages: Sequence[dict[str, str]]) -> str:
    """Plain-text view of a prompt, for snapshots and inspection."""
    return "\n".join(f"=== {m['role']} ===\n{m['content']}" for m in messages) + "\n"


# --- citations and clean answers ----------------------------------------------------

_ITEM = r"\d+(?:\s*[-–]\s*\d+)?"
_MARKER = re.compile(rf"\[\s*({_ITEM}(?:\s*[,;]\s*{_ITEM})*)\s*\]")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?)\]])")
_MULTISPACE = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True, slots=True)
class Citation:
    number: int
    chunk_id: str | None
    section_names: tuple[str, ...]
    provenance: tuple[Span, ...]


@dataclass(frozen=True, slots=True)
class ParsedAnswer:
    raw: str
    text: str
    """Answer with citation markers removed and whitespace trimmed (used for scoring)."""
    citations: tuple[Citation, ...]
    """Valid citations, in order of first appearance, without duplicates."""
    invalid: tuple[int, ...]
    """Cited numbers that match no context block (dropped)."""


def _marker_numbers(body: str) -> list[int]:
    numbers = []
    for item in re.split(r"\s*[,;]\s*", body.strip()):
        parts = re.split(r"\s*[-–]\s*", item, maxsplit=1)
        numbers.extend(_expand(parts[0], parts[1] if len(parts) > 1 else None))
    return numbers


def _expand(low: str, high: str | None) -> list[int]:
    start = int(low)
    if high is None:
        return [start]
    end = int(high)
    if end < start or end - start > 50:  # not a sensible range: keep the endpoints only
        return [start, end]
    return list(range(start, end + 1))


_SPECIAL_ANSWERS = {"yes": "Yes", "no": "No", "unanswerable": UNANSWERABLE}


def clean_answer(raw: str) -> str:
    """``raw`` without citation markers, with whitespace tidied and trimmed.

    A bare yes/no/unanswerable answer with other casing or trailing punctuation
    (``"No."``, ``"yes"``) becomes the exact contract form (``"No"``, ``"Yes"``).
    """
    text = _MARKER.sub(" ", raw)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _MULTISPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.strip().splitlines()).strip()
    return _SPECIAL_ANSWERS.get(text.rstrip(".!").strip().lower(), text)


def parse_answer(raw: str, blocks: Sequence[ContextBlock]) -> ParsedAnswer:
    """Citations resolved against ``blocks`` and the clean answer text."""
    by_number = {b.number: b for b in blocks}
    valid: dict[int, Citation] = {}
    invalid: dict[int, None] = {}
    for match in _MARKER.finditer(raw):
        for number in _marker_numbers(match.group(1)):
            block = by_number.get(number)
            if block is None:
                invalid.setdefault(number, None)
            elif number not in valid:
                valid[number] = Citation(number, block.chunk_id, block.section_names,
                                         block.provenance)
    return ParsedAnswer(raw, clean_answer(raw), tuple(valid.values()), tuple(invalid))


# --- one answer ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    mode: str
    messages: tuple[dict[str, str], ...]
    answer: ParsedAnswer
    model: str
    cached: bool
    finish_reason: str | None
    usage: dict[str, Any]
    attempts: int = 0
    """API calls made for this answer (0 when served from the cache)."""


def generate_answer(
    client: Any, question: str, blocks: Sequence[ContextBlock] = (), mode: str = "retrieval"
) -> GeneratedAnswer:
    """Ask ``client`` (a :class:`sarag.llm.DeepSeekClient`) and parse the answer."""
    messages = build_messages(question, blocks, mode)
    completion = client.complete(messages)
    return GeneratedAnswer(
        mode=mode,
        messages=tuple(messages),
        answer=parse_answer(completion.text, blocks),
        model=completion.model,
        cached=completion.cached,
        finish_reason=completion.finish_reason,
        usage=completion.usage,
        attempts=completion.attempts,
    )
