"""Group 3: chunking strategies (chunking spec, design D3)."""

import numpy as np
import pytest

from conftest import hashing_embedder
from sarag.chunking import (
    HEADING,
    JOIN,
    Span,
    InvalidParamsError,
    UnknownStrategyError,
    chunk_document,
    fixed_windows,
    heading_prefix,
    linearise,
    provenance_text,
    resolve_params,
    semantic_breaks,
    span_text,
    strategy_ids,
)
from sarag.document import Document
from sarag.tokens import MAX_CONTENT_TOKENS

ALL = ("F", "SEM", "P", "SEC", "SEC+H")


def para(n, word="data"):
    """A paragraph of exactly ``n`` tokens: ``n - 1`` one-token words and a period."""
    return " ".join([word] * (n - 1)) + "."


def long_paragraph(n_sentences, words_per_sentence=19, word="data"):
    """Sentences of ``words_per_sentence + 1`` tokens each ("Data data ... data.")."""
    sentence = "Data " + " ".join([word] * (words_per_sentence - 1)) + "."
    return " ".join([sentence] * n_sentences)


def chunk(doc, strategy, counter, **params):
    return chunk_document(doc, strategy, params, counter=counter, embedder=hashing_embedder)


@pytest.fixture(scope="module")
def mixed_doc():
    """Short, medium and over-long paragraphs, a nested and an empty section name."""
    return Document.build(
        id="mixed",
        title="A Mixed Paper",
        sections=[
            ("Abstract", [para(60)]),
            ("Introduction", [para(80), para(80), para(120), "  Padded paragraph text.  "]),
            ("Method", []),
            ("Method ::: Encoder", [long_paragraph(40), para(300)]),
            ("", [para(30)]),
            ("Results", [para(50), "One sentence " + " ".join(["data"] * 700) + " end."]),
        ],
    )


# --- 3.1: provenance ----------------------------------------------------------


@pytest.mark.parametrize("strategy", ALL)
def test_provenance_reproduces_chunk_text(strategy, counter, qasper_doc, mixed_doc):
    for doc in (qasper_doc, mixed_doc):
        chunks = chunk(doc, strategy, counter)
        assert chunks
        for c in chunks:
            assert provenance_text(doc, c.provenance) == c.text
            assert c.doc_id == doc.id and c.strategy == strategy
            for span in c.provenance:
                section = doc.sections[span.section_index]
                source = section.name if span.paragraph_index == HEADING else (
                    section.paragraphs[span.paragraph_index].text
                )
                assert 0 <= span.start < span.end <= len(source)


@pytest.mark.parametrize("strategy", ALL)
def test_chunks_cover_all_paragraph_text(strategy, counter, mixed_doc):
    """Ignoring whitespace, the union of chunk content contains every paragraph."""
    chunks = chunk(mixed_doc, strategy, counter)
    covered = {}
    for c in chunks:
        for span in c.provenance:
            if span.paragraph_index != HEADING:
                key = (span.section_index, span.paragraph_index)
                covered.setdefault(key, set()).update(range(span.start, span.end))
    for p in mixed_doc.paragraphs():
        chars = covered.get((p.section_index, p.index), set())
        assert all(i in chars for i, ch in enumerate(p.text) if not ch.isspace())


@pytest.mark.parametrize("strategy", ALL)
def test_no_embedded_text_exceeds_the_model_limit(strategy, counter, qasper_doc, mixed_doc):
    for doc in (qasper_doc, mixed_doc):
        for c in chunk(doc, strategy, counter):
            assert c.n_tokens == counter.count(c.text)
            assert counter.count(c.embed_text) <= MAX_CONTENT_TOKENS


def test_chunk_ids_are_unique_and_ordered(counter, mixed_doc):
    chunks = chunk(mixed_doc, "SEC+H", counter)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].id == "mixed#SEC+H#0"
    assert len({c.id for c in chunks}) == len(chunks)


# --- 3.2: registry ------------------------------------------------------------


def test_registry_lists_the_five_strategies():
    assert strategy_ids() == ALL


def test_unknown_strategy_lists_valid_identifiers(qasper_doc, counter):
    with pytest.raises(UnknownStrategyError) as info:
        chunk_document(qasper_doc, "FIXED", counter=counter)
    for strategy in ALL:
        assert strategy in str(info.value)


def test_params_come_from_config_with_defaults(counter):
    assert resolve_params("SEC", {"target": 128}) == {"target": 128, "max_tokens": 510}
    assert resolve_params("F") == {"size": 256, "overlap": 50}


@pytest.mark.parametrize(
    "strategy, params",
    [
        ("F", {"size": 256, "overlap": 256}),
        ("F", {"size": 600}),
        ("F", {"window": 256}),
        ("SEC", {"target": 300, "max_tokens": 200}),
        ("P", {"max_tokens": 512}),
        ("SEM", {"percentile": 100}),
        ("SEC+H", {"target": True}),
    ],
)
def test_invalid_params_are_rejected(strategy, params):
    with pytest.raises(InvalidParamsError):
        resolve_params(strategy, params)


@pytest.mark.parametrize("strategy", ALL)
def test_output_is_deterministic(strategy, counter, qasper_doc, mixed_doc):
    for doc in (qasper_doc, mixed_doc):
        assert chunk(doc, strategy, counter) == chunk(doc, strategy, counter)


# --- 3.3: F ---------------------------------------------------------------------


def test_fixed_windows_length_overlap_and_coverage():
    windows = fixed_windows(1000, 256, 50)
    assert all(end - start == 256 for start, end in windows[:-1])
    assert all(b[0] == a[1] - 50 for a, b in zip(windows, windows[1:]))
    covered = set().union(*(range(s, e) for s, e in windows))
    assert covered == set(range(1000))
    assert fixed_windows(100, 256, 50) == [(0, 100)]
    assert fixed_windows(0, 256, 50) == []


def test_f_chunks_on_a_1000_token_text(counter):
    words = ["the", "cat", "sat", "on", "mat", "dog", "ran", "far", "sun", "star"]
    text = " ".join(words[i % len(words)] + str(i % 7) for i in range(500))  # 2 tokens per word
    doc = Document.build("f", "T", [("", [text])])
    assert counter.count(text) == 1000
    chunks = chunk(doc, "F", counter, size=256, overlap=50)
    assert all(c.n_tokens == 256 for c in chunks[:-1])
    for a, b in zip(chunks, chunks[1:]):
        assert counter.tokenize(a.text)[-50:] == counter.tokenize(b.text)[:50]
    assert chunks[0].text.startswith(text[:10]) and chunks[-1].text.endswith(text[-10:])


def test_f_uses_headings_as_lines_and_crosses_sections(counter, qasper_doc):
    lin = linearise(qasper_doc)
    assert lin.text.startswith("Abstract\n\nWe study unit tests")
    assert "\n\nEncoder\n\n  The encoder uses BERT.  \n\n" in lin.text  # last ::: part only
    assert "Method ::: Encoder" not in lin.text
    chunks = chunk(qasper_doc, "F", counter)
    assert len(chunks) == 1  # the whole fixture is shorter than one window
    assert chunks[0].text == lin.text
    assert len(chunks[0].section_indices) == len(qasper_doc.sections)
    heading = chunks[0].provenance[0]
    assert heading.paragraph_index == HEADING and span_text(qasper_doc, heading) == "Abstract"


# --- 3.4: P ---------------------------------------------------------------------


def test_p_one_chunk_per_paragraph(counter):
    doc = Document.build(
        "p", "T", [(f"S{i}", [para(20 + j) for j in range(3)]) for i in range(4)]
    )
    assert doc.num_paragraphs == 12
    chunks = chunk(doc, "P", counter)
    assert len(chunks) == 12
    for c, p in zip(chunks, doc.paragraphs()):
        assert c.provenance == (Span(p.section_index, p.index, 0, len(p.text)),)
        assert c.text == p.text


def test_p_splits_long_paragraph_at_sentences(counter):
    text = long_paragraph(40)  # 40 sentences of 20 tokens
    doc = Document.build("p", "T", [("S", [text])])
    chunks = chunk(doc, "P", counter)
    assert len(chunks) == 2
    assert all(c.n_tokens <= MAX_CONTENT_TOKENS for c in chunks)
    assert all(c.text.startswith("Data") and c.text.endswith(".") for c in chunks)
    assert [c.n_tokens for c in chunks] == [500, 300]


def test_p_respects_a_smaller_cap_and_splits_overlong_sentences(counter):
    text = long_paragraph(3) + " " + " ".join(["data"] * 120) + "."
    doc = Document.build("p", "T", [("S", [text])])
    chunks = chunk(doc, "P", counter, max_tokens=50)
    assert all(c.n_tokens <= 50 for c in chunks)
    assert [c.n_tokens for c in chunks[:2]] == [40, 50]  # 2 sentences, then a token window


# --- 3.5: SEC -------------------------------------------------------------------


def test_sec_merges_short_paragraphs_up_to_target(counter):
    doc = Document.build("s", "T", [("Method", [para(80)] * 4)])
    chunks = chunk(doc, "SEC", counter, target=256)
    assert [[s.paragraph_index for s in c.provenance] for c in chunks] == [[0, 1, 2], [3]]
    assert [c.n_tokens for c in chunks] == [240, 80]
    assert chunks[0].text == JOIN.join([para(80)] * 3)


def test_sec_never_crosses_sections(counter):
    doc = Document.build("s", "T", [("A", [para(100), para(50)]), ("B", [para(50), para(100)])])
    chunks = chunk(doc, "SEC", counter, target=256)
    assert [[(s.section_index, s.paragraph_index) for s in c.provenance] for c in chunks] == [
        [(0, 0), (0, 1)],
        [(1, 0), (1, 1)],
    ]


@pytest.mark.parametrize("strategy", ["SEC", "SEC+H"])
def test_sec_chunks_stay_within_one_section(strategy, counter, qasper_doc, mixed_doc):
    for doc in (qasper_doc, mixed_doc):
        assert all(len(c.section_indices) == 1 for c in chunk(doc, strategy, counter))


def test_sec_splits_only_paragraphs_over_the_cap(counter, mixed_doc):
    chunks = chunk(mixed_doc, "SEC", counter)
    by_paragraph = {}
    for c in chunks:
        for s in c.provenance:
            by_paragraph.setdefault((s.section_index, s.paragraph_index), []).append(s)
    long_ids = {(3, 0), (5, 1)}  # 800 and 703 tokens
    for key, spans in by_paragraph.items():
        text = mixed_doc.paragraph(*key).text
        if key in long_ids:
            assert len(spans) > 1
        else:
            assert spans == [Span(key[0], key[1], 0, len(text))]  # whole, verbatim
    medium = next(c for c in chunks if c.provenance[0].section_index == 3 and c.provenance[0].paragraph_index == 1)
    assert medium.n_tokens == 300  # over the target, under the cap: kept whole


# --- 3.6: SEC+H -----------------------------------------------------------------


def test_sec_h_has_sec_boundaries_and_content(counter, qasper_doc, mixed_doc):
    for doc in (qasper_doc, mixed_doc):
        sec, sec_h = chunk(doc, "SEC", counter), chunk(doc, "SEC+H", counter)
        assert [c.provenance for c in sec] == [c.provenance for c in sec_h]
        assert [c.text for c in sec] == [c.text for c in sec_h]
        assert [c.n_tokens for c in sec] == [c.n_tokens for c in sec_h]  # prefix not counted
        assert all(c.prefix == "" and c.embed_text == c.text for c in sec)


def test_sec_h_prefix_format(counter):
    doc = Document.build("h", "X", [("Experiments", [para(20)]), ("Method ::: Encoder", [para(9)])])
    first, second = chunk(doc, "SEC+H", counter)
    assert first.prefix == "X > Experiments"
    assert first.embed_text == "X > Experiments\n" + first.text
    assert first.embed_text.startswith("X > Experiments")
    assert second.prefix == "X > Method > Encoder"
    assert heading_prefix("X", "") == "X"
    assert heading_prefix("", "Intro") == "Intro"


def test_sec_h_prefix_reserves_room_under_the_cap(counter):
    title = "A Very Long Title " * 10
    doc = Document.build("h", title, [("Results", [long_paragraph(25)])])  # 500 tokens
    prefix_tokens = counter.count(heading_prefix(title, "Results"))
    chunks = chunk(doc, "SEC+H", counter)
    assert len(chunks) > 1  # 500 content tokens no longer fit next to the prefix
    assert all(c.n_tokens <= MAX_CONTENT_TOKENS - prefix_tokens for c in chunks)
    assert [c.provenance for c in chunk(doc, "SEC", counter)] == [c.provenance for c in chunks]


# --- 3.7: SEM -------------------------------------------------------------------


def topic_embedder(texts):
    """One direction per topic: sentences about cats vs. sentences about planets."""
    return np.array([[1.0, 0.0] if "cat" in t.lower() else [0.0, 1.0] for t in texts])


def test_semantic_breaks_above_percentile():
    vectors = np.array([[1, 0]] * 5 + [[0, 1]] * 5, dtype=float)
    breaks = semantic_breaks(vectors, 95)
    assert breaks.tolist() == [False] * 4 + [True] + [False] * 4
    assert not semantic_breaks(np.ones((4, 2)), 95).any()  # equal distances: no break
    assert semantic_breaks(np.ones((1, 2)), 95).size == 0


def test_sem_planted_topic_shift_creates_a_boundary(counter):
    cats = ["The cat sat on the mat.", "A cat likes warm milk.", "Every cat sleeps a lot."]
    planets = ["Mars is a planet.", "Each planet has an orbit.", "The planet Venus is hot."]
    doc = Document.build("sem", "T", [("", [" ".join(cats + planets)])])
    chunks = chunk_document(doc, "SEM", counter=counter, embedder=topic_embedder)
    assert [c.text for c in chunks] == [" ".join(cats), " ".join(planets)]
    assert provenance_text(doc, chunks[1].provenance) == chunks[1].text


def test_sem_ignores_section_boundaries(counter):
    doc = Document.build("sem", "T", [("Cat one", ["A cat sat."]), ("Cat two", ["The cat ran."])])
    chunks = chunk_document(doc, "SEM", counter=counter, embedder=topic_embedder)
    assert len(chunks) == 1
    assert chunks[0].section_indices == (0, 1)
    assert chunks[0].text == "Cat one\n\nA cat sat.\n\nCat two\n\nThe cat ran."


def test_sem_respects_the_cap(counter, mixed_doc):
    chunks = chunk_document(
        mixed_doc, "SEM", {"max_tokens": 64}, counter=counter, embedder=topic_embedder
    )
    assert max(c.n_tokens for c in chunks) <= 64
    assert len(chunks) > 1


@pytest.mark.model
def test_sem_with_bge_finds_a_planted_topic_shift(counter):
    cooking = [
        "Preheat the oven to two hundred degrees.",
        "Whisk the eggs with sugar until the mixture is pale.",
        "Fold the flour gently into the batter.",
        "Bake the cake for thirty minutes.",
        "Let the cake cool before slicing it.",
    ]
    astronomy = [
        "Jupiter is the largest planet in the solar system.",
        "Its moons were first observed by Galileo.",
        "The Great Red Spot is a giant storm.",
        "Saturn has the most visible rings of any planet.",
        "Telescopes reveal thousands of distant galaxies.",
    ]
    doc = Document.build("sem", "T", [("", [" ".join(cooking + astronomy)])])
    chunks = chunk_document(doc, "SEM", {"percentile": 90}, counter=counter)
    boundaries = {c.provenance[0].start for c in chunks}
    assert doc.sections[0].paragraphs[0].text.index(astronomy[0]) in boundaries
