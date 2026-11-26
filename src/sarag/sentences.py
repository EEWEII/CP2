"""Rule-based sentence splitting with character offsets.

A sentence ends at ``.``, ``!`` or ``?`` (optionally followed by closing quotes
or brackets) when whitespace follows and the next text starts like a sentence
(an upper-case letter or a digit, possibly after an opening quote or bracket).
A period does not end a sentence after a known abbreviation (``e.g.``,
``et al.``, ``Fig.``), a single capital initial, or a letter-dot token such as
``U.S.``. Decimals like ``0.9`` are never split because no whitespace follows
the period.

The splitter is deterministic and needs no model or download. It is used for
splitting long paragraphs (``P``, ``SEC``) and for the ``SEM`` sentence units.
"""

from __future__ import annotations

import re

_ABBREVIATIONS = frozenset(
    {
        "al", "approx", "cf", "ch", "dr", "e.g", "eq", "eqs", "fig", "figs", "i.e",
        "inc", "jr", "ltd", "mr", "mrs", "ms", "no", "nos", "pp", "prof", "ref",
        "refs", "resp", "sec", "secs", "sr", "st", "tab", "viz", "vol", "vs",
    }
)
_CANDIDATE = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s)")
_OPENERS = "\"'“‘(["
_DOTTED = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]")  # "U.S", "e.g", but not "0.8"


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` character spans of the sentences of ``text``.

    Spans are in order, do not overlap, and exclude surrounding whitespace.
    Whitespace-only text gives no sentences.
    """
    spans: list[tuple[int, int]] = []
    start = _skip_whitespace(text, 0)
    for match in _CANDIDATE.finditer(text):
        if match.start() < start:
            continue
        nxt = _skip_whitespace(text, match.end())
        if nxt >= len(text):
            break
        if not _starts_sentence(text, nxt):
            continue
        if text[match.start()] == "." and _is_abbreviation(text, start, match.start()):
            continue
        spans.append((start, match.end()))
        start = nxt
    end = len(text.rstrip())
    if start < end:
        spans.append((start, end))
    return spans


def _skip_whitespace(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _starts_sentence(text: str, i: int) -> bool:
    ch = text[i]
    if ch in _OPENERS and i + 1 < len(text):
        ch = text[i + 1]
    return ch.isupper() or ch.isdigit()


def _is_abbreviation(text: str, sentence_start: int, period: int) -> bool:
    word_start = period
    while word_start > sentence_start and not text[word_start - 1].isspace():
        word_start -= 1
    word = text[word_start:period].lstrip(_OPENERS)
    if not word:
        return False
    if word.lower() in _ABBREVIATIONS:
        return True
    if len(word) == 1 and word.isalpha() and word.isupper():
        return True  # an initial, as in "J. Smith"
    return _DOTTED.fullmatch(word) is not None
