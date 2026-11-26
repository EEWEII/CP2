"""Group 4: retrieval (retrieval spec, design D4)."""

import dataclasses

import numpy as np
import pytest

from conftest import hashing_embedder
from sarag.cache import EmbeddingCache, params_hash
from sarag.chunking import chunk_document, provenance_text, resolve_params
from sarag.document import Document
from sarag.retrieval import (
    BGE_QUERY_INSTRUCTION,
    BM25Retriever,
    DenseRetriever,
    RetrievalError,
    ScoredChunk,
    UnknownMethodError,
    make_retriever,
    pack_budget,
    rank_by_score,
    retrieve,
    top_k,
    total_tokens,
)

PARAGRAPHS = [
    "We introduce a new dataset of questions about scientific papers.",
    "The encoder is a bidirectional LSTM with attention over word embeddings.",
    "Results show that our model outperforms BERT on the test set by two points.",
    "Annotators were paid crowd workers recruited on Amazon Mechanical Turk.",
    "We train with Adam, a learning rate of 0.001, and a batch size of 32.",
    "Error analysis reveals that negation remains the main source of mistakes.",
    "Future work will extend the approach to multilingual corpora.",
]


def para(n, word="data"):
    """A paragraph of exactly ``n`` tokens."""
    return " ".join([word] * (n - 1)) + "."


def make_doc(doc_id="paperA", paragraphs=PARAGRAPHS):
    return Document.build(id=doc_id, title="Paper " + doc_id, sections=[("Body", paragraphs)])


def chunks_of(doc, counter, strategy="P", **params):
    return chunk_document(doc, strategy, params, counter=counter, embedder=hashing_embedder)


class CountingEmbedder:
    """``hashing_embedder`` that records every text it embeds."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return hashing_embedder(texts)

    @property
    def n_texts(self):
        return sum(len(c) for c in self.calls)


def constant_embedder(texts):
    return np.ones((len(texts), 8), dtype=np.float32)


# --- 4.1: dense retrieval -------------------------------------------------------


def test_dense_ranks_a_lexically_identical_paragraph_first(counter):
    doc = make_doc()
    index = DenseRetriever(embedder=hashing_embedder).index(chunks_of(doc, counter))
    for paragraph in doc.paragraphs():
        ranked = index.rank(paragraph.text)
        assert ranked[0].chunk.provenance[0].paragraph_index == paragraph.index


def test_dense_scores_are_descending_cosines(counter):
    chunks = chunks_of(make_doc(), counter)
    retriever = DenseRetriever(embedder=hashing_embedder)
    ranked = retriever.index(chunks).rank("Which optimizer and learning rate are used?")
    assert [r.rank for r in ranked] == list(range(1, len(chunks) + 1))
    assert [r.score for r in ranked] == sorted((r.score for r in ranked), reverse=True)
    query = hashing_embedder([BGE_QUERY_INSTRUCTION + "Which optimizer and learning rate are used?"])[0]
    for r in ranked:
        vector = hashing_embedder([r.chunk.embed_text])[0]
        assert r.score == pytest.approx(float(vector @ query))


def test_dense_query_gets_the_bge_instruction_and_chunks_do_not(counter):
    embedder = CountingEmbedder()
    chunks = chunks_of(make_doc(), counter)
    index = DenseRetriever(embedder=embedder).index(chunks)
    index.rank("What dataset is used?")
    chunk_call, query_call = embedder.calls
    assert chunk_call == [c.embed_text for c in chunks]
    assert query_call == [BGE_QUERY_INSTRUCTION + "What dataset is used?"]


def test_dense_embeds_the_heading_prefix(counter):
    embedder = CountingEmbedder()
    chunks = chunks_of(make_doc(), counter, "SEC+H")
    DenseRetriever(embedder=embedder).index(chunks)
    assert embedder.calls[0][0].startswith("Paper paperA > Body\n")


@pytest.mark.parametrize("retriever", [DenseRetriever(embedder=constant_embedder), BM25Retriever()])
def test_ties_are_broken_by_document_order(retriever, counter):
    chunks = chunks_of(make_doc(), counter)
    # Equal vectors (dense) or no shared terms (BM25) give equal scores for every chunk.
    ranked = retriever.index(list(reversed(chunks))).rank("zzz qqq")
    assert len({r.score for r in ranked}) == 1
    assert [r.chunk.index for r in ranked] == list(range(len(chunks)))


def test_rank_by_score_breaks_ties_by_chunk_index(counter):
    chunks = chunks_of(make_doc(), counter)[:4]
    ranked = rank_by_score(chunks, [0.5, 0.9, 0.5, 0.9])
    assert [r.chunk.index for r in ranked] == [1, 3, 0, 2]


@pytest.mark.parametrize("method", ["dense", "bm25"])
def test_retrieval_is_scoped_to_one_paper(method, counter):
    a, b = make_doc("paperA"), make_doc("paperB")
    kwargs = {"embedder": hashing_embedder} if method == "dense" else {}
    retriever = make_retriever(method, **kwargs)
    index = retriever.index(chunks_of(a, counter))
    assert index.doc_id == "paperA"
    assert {r.chunk.doc_id for r in index.rank(PARAGRAPHS[2])} == {"paperA"}
    with pytest.raises(RetrievalError, match="one document"):
        retriever.index(chunks_of(a, counter) + chunks_of(b, counter))


def test_index_rejects_mixed_strategies(counter):
    doc = make_doc()
    with pytest.raises(RetrievalError, match="one strategy"):
        BM25Retriever().index(chunks_of(doc, counter, "P") + chunks_of(doc, counter, "SEC"))


def test_unknown_method_lists_valid_methods():
    with pytest.raises(UnknownMethodError, match="dense, bm25"):
        make_retriever("splade")


@pytest.mark.parametrize("retriever", [DenseRetriever(embedder=hashing_embedder), BM25Retriever()])
def test_empty_document_returns_nothing(retriever):
    assert retriever.index([]).rank("anything") == ()


@pytest.mark.model
def test_bge_ranks_a_lexically_identical_paragraph_first(counter):
    doc = make_doc()
    for strategy in ("P", "SEC+H"):
        chunks = chunks_of(doc, counter, strategy, **({"target": 16} if strategy == "SEC+H" else {}))
        index = DenseRetriever().index(chunks)
        for paragraph in doc.paragraphs():
            top = index.rank(paragraph.text)[0].chunk
            assert any(s.paragraph_index == paragraph.index for s in top.provenance), strategy


# --- 4.2: embedding cache -------------------------------------------------------


def test_second_run_computes_no_new_embeddings(tmp_path, counter):
    docs = [make_doc("paperA"), make_doc("paperB", PARAGRAPHS[::-1])]
    params = resolve_params("SEC", {"target": 32})

    def run():
        embedder, cache = CountingEmbedder(), EmbeddingCache(tmp_path, model_id="hashing")
        retriever = DenseRetriever(embedder=embedder, cache=cache)
        rankings = []
        for doc in docs:
            index = retriever.index(chunks_of(doc, counter, "SEC", **params), params)
            rankings.append(index.rank("What optimizer is used?"))
        return embedder, cache, rankings

    first_embedder, first_cache, first = run()
    assert first_cache.misses == 2 and first_cache.hits == 0
    assert first_cache.computed > 0

    second_embedder, second_cache, second = run()
    assert second_cache.hits == 2 and second_cache.misses == 0 and second_cache.computed == 0
    # Only the two queries were embedded; no chunk text was.
    assert second_embedder.calls == [[BGE_QUERY_INSTRUCTION + "What optimizer is used?"]] * 2
    assert [[(r.chunk.id, r.score) for r in rk] for rk in first] == [
        [(r.chunk.id, r.score) for r in rk] for rk in second
    ]


def test_changed_params_trigger_re_embedding(tmp_path, counter):
    doc = make_doc()
    cache = EmbeddingCache(tmp_path, model_id="hashing")
    embedder = CountingEmbedder()
    retriever = DenseRetriever(embedder=embedder, cache=cache)
    for target in (32, 32, 64):
        params = resolve_params("SEC", {"target": target})
        retriever.index(chunks_of(doc, counter, "SEC", **params), params)
    assert (cache.misses, cache.hits) == (2, 1)
    assert len(embedder.calls) == 2
    assert cache.path("SEC", {"target": 32, "max_tokens": 510}, doc.id) != cache.path(
        "SEC", {"target": 64, "max_tokens": 510}, doc.id
    )


def test_cache_key_is_strategy_params_and_document(tmp_path):
    cache = EmbeddingCache(tmp_path, model_id="BAAI/bge-base-en-v1.5@a5beb1e3e68b")
    params = {"target": 256, "max_tokens": 510}
    path = cache.path("SEC+H", params, "1909.00694")
    assert path.relative_to(tmp_path).parts == (
        "BAAI_bge-base-en-v1.5@a5beb1e3e68b-" + path.relative_to(tmp_path).parts[0][-12:],
        "SEC+H",
        params_hash(params),
        "1909.00694.npz",
    )
    assert params_hash({"max_tokens": 510, "target": 256}) == params_hash(params)
    assert cache.path("SEC", params, "1909.00694") != path
    assert cache.path("SEC+H", params, "1909.00695") != path


def test_stale_entry_with_different_texts_is_recomputed(tmp_path, counter):
    """Same key but different chunk texts (e.g. after a chunker change): never reuse."""
    cache = EmbeddingCache(tmp_path, model_id="hashing")
    embedder = CountingEmbedder()
    params = resolve_params("P")
    retriever = DenseRetriever(embedder=embedder, cache=cache)
    retriever.index(chunks_of(make_doc(), counter), params)
    changed = make_doc(paragraphs=PARAGRAPHS[:-1] + ["A changed final paragraph."])
    retriever.index(chunks_of(changed, counter), params)
    assert (cache.misses, cache.hits) == (2, 0)


def test_corrupt_cache_file_is_recomputed(tmp_path, counter):
    cache = EmbeddingCache(tmp_path, model_id="hashing")
    params = resolve_params("P")
    chunks = chunks_of(make_doc(), counter)
    DenseRetriever(embedder=hashing_embedder, cache=cache).index(chunks, params)
    cache.path("P", params, "paperA").write_bytes(b"not an npz file")
    DenseRetriever(embedder=hashing_embedder, cache=cache).index(chunks, params)
    assert cache.misses == 2


def test_cache_needs_params(tmp_path, counter):
    retriever = DenseRetriever(embedder=hashing_embedder, cache=EmbeddingCache(tmp_path))
    with pytest.raises(RetrievalError, match="params"):
        retriever.index(chunks_of(make_doc(), counter))


# --- 4.3: token budget and top-k ------------------------------------------------


def ranked_in_order(chunks):
    """Ranking that follows the given chunk order."""
    return tuple(ScoredChunk(c, 1.0 - i / 100, i + 1) for i, c in enumerate(chunks))


def test_budget_truncates_the_last_chunk_to_reach_b_exactly(counter):
    doc = make_doc(paragraphs=[para(400, "alpha"), para(400, "beta"), para(400, "gamma")])
    chunks = chunks_of(doc, counter)
    assert [c.n_tokens for c in chunks] == [400, 400, 400]
    packed = pack_budget(ranked_in_order(chunks), 1000, counter)
    assert [p.chunk.id for p in packed] == [c.id for c in chunks]
    assert packed[0].chunk == chunks[0] and packed[1].chunk == chunks[1]
    assert [p.truncated for p in packed] == [False, False, True]
    third = packed[2].chunk
    assert third.n_tokens == 200 and counter.count(third.text) == 200
    assert chunks[2].text.startswith(third.text)
    assert provenance_text(doc, third.provenance) == third.text
    assert total_tokens(packed) == 1000


def test_document_smaller_than_budget_returns_everything(counter):
    doc = make_doc(paragraphs=[para(200), para(250), para(150)])
    chunks = chunks_of(doc, counter)
    packed = pack_budget(ranked_in_order(chunks), 1000, counter)
    assert [p.chunk for p in packed] == list(chunks)
    assert not any(p.truncated for p in packed)
    assert total_tokens(packed) == 600


def test_budget_ending_on_a_chunk_boundary_adds_nothing_more(counter):
    chunks = chunks_of(make_doc(paragraphs=[para(500), para(500), para(100)]), counter)
    packed = pack_budget(ranked_in_order(chunks), 1000, counter)
    assert len(packed) == 2 and total_tokens(packed) == 1000
    assert not any(p.truncated for p in packed)


def test_budget_follows_rank_order_not_document_order(counter):
    chunks = chunks_of(make_doc(paragraphs=[para(300), para(300), para(300)]), counter)
    packed = pack_budget(ranked_in_order([chunks[2], chunks[0], chunks[1]]), 500, counter)
    assert [p.chunk.index for p in packed] == [2, 0]
    assert [p.chunk.n_tokens for p in packed] == [300, 200]


def test_truncated_multi_paragraph_chunk_keeps_exact_provenance(counter):
    doc = make_doc(paragraphs=[para(40, "alpha"), para(40, "beta"), para(40, "gamma")])
    (chunk,) = chunks_of(doc, counter, "SEC+H", target=256)
    for budget in (1, 39, 40, 41, 75, 119):
        (item,) = pack_budget(ranked_in_order([chunk]), budget, counter)
        cut = item.chunk
        assert cut.n_tokens == budget and item.truncated
        assert provenance_text(doc, cut.provenance) == cut.text
        assert cut.prefix == chunk.prefix and cut.id == chunk.id


def test_budget_cut_inside_a_word_keeps_the_original_token_count(counter):
    word = "unbelievably"  # several WordPiece tokens
    doc = make_doc(paragraphs=[" ".join([word] * 20)])
    (chunk,) = chunks_of(doc, counter)
    pieces = len(counter.tokenize(word))
    assert pieces > 1
    (item,) = pack_budget(ranked_in_order([chunk]), pieces + 1, counter)
    assert item.chunk.n_tokens == pieces + 1
    assert chunk.text.startswith(item.chunk.text)
    assert provenance_text(doc, item.chunk.provenance) == item.chunk.text


def test_top_k_returns_the_k_best_untruncated(counter):
    doc = make_doc(paragraphs=[para(30 + i, f"w{i}") for i in range(20)])
    chunks = chunks_of(doc, counter)
    assert len(chunks) == 20
    ranked = rank_by_score(chunks, [float(i % 7) for i in range(20)])
    best = top_k(ranked, 3)
    assert best == ranked[:3]
    assert [b.chunk for b in best] == [chunks[6], chunks[13], chunks[5]]
    assert not any(b.truncated for b in best)


def test_retrieve_cuts_by_budget_or_k(counter):
    chunks = chunks_of(make_doc(), counter)
    index = DenseRetriever(embedder=hashing_embedder).index(chunks)
    question = PARAGRAPHS[3]
    assert retrieve(index, question, k=2) == index.rank(question)[:2]
    packed = retrieve(index, question, budget=20, counter=counter)
    assert total_tokens(packed) == 20 and packed[0].chunk.id == index.rank(question)[0].chunk.id
    with pytest.raises(RetrievalError, match="exactly one"):
        retrieve(index, question)
    with pytest.raises(RetrievalError, match="exactly one"):
        retrieve(index, question, budget=10, k=1)


@pytest.mark.parametrize("bad", [0, -5, 2.5, True, None])
def test_invalid_budget_and_k_are_rejected(bad, counter):
    ranked = ranked_in_order(chunks_of(make_doc(), counter))
    with pytest.raises(RetrievalError):
        pack_budget(ranked, bad, counter)
    with pytest.raises(RetrievalError):
        top_k(ranked, bad)


# --- 4.4: BM25 ------------------------------------------------------------------


def test_bm25_returns_ranked_scored_results_from_one_document(counter):
    chunks = chunks_of(make_doc(), counter)
    index = make_retriever("bm25").index(chunks)
    assert index.method == "bm25"
    ranked = index.rank("Which crowd workers annotated it, on Mechanical Turk?")
    assert len(ranked) == len(chunks)
    assert {r.chunk.doc_id for r in ranked} == {"paperA"}
    assert ranked[0].chunk.text == PARAGRAPHS[3]
    assert ranked[0].score > 0
    assert [r.score for r in ranked] == sorted((r.score for r in ranked), reverse=True)
    assert [r.rank for r in ranked] == list(range(1, len(chunks) + 1))


def test_bm25_is_case_insensitive_and_uses_embed_text(counter):
    doc = make_doc()
    index = BM25Retriever().index(chunks_of(doc, counter))
    assert index.rank("bert TEST set")[0].chunk.text == PARAGRAPHS[2]
    # SEC+H prefix terms are part of embed_text, so they are searchable.
    doc2 = Document.build(
        id="p2",
        title="T",
        sections=[("Corpus", [PARAGRAPHS[0]]), ("Model", [PARAGRAPHS[1]]), ("Training", [PARAGRAPHS[4]])],
    )
    ranked = BM25Retriever().index(chunks_of(doc2, counter, "SEC+H")).rank("training")
    assert ranked[0].chunk.prefix == "T > Training"


def test_bm25_works_with_the_budget_packer(counter):
    chunks = chunks_of(make_doc(), counter)
    packed = retrieve(BM25Retriever().index(chunks), "learning rate batch size", budget=15)
    assert total_tokens(packed) == 15
    assert packed[0].truncated and PARAGRAPHS[4].startswith(packed[0].chunk.text)
