"""Paper QA: ask questions about one uploaded research paper (design D11, paper-qa-app spec).

Run from the project root with ``streamlit run app/streamlit_app.py`` (see ``docs/app.md``).
All pipeline logic lives in :mod:`sarag.paper_qa`; this file only draws the page.
"""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from sarag import paper_qa
from sarag.cache import EmbeddingCache, LLMCache
from sarag.generation import PROMPT_VERSION, UNANSWERABLE
from sarag.llm import DEFAULT_MODEL, DeepSeekClient, LLMError, MissingAPIKeyError, load_api_key
from sarag.parsing import ParseError, ParsedCache, file_hash
from sarag.retrieval import DenseRetriever
from sarag.tokens import default_counter

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
CACHE_DIR = ROOT / "cache"

BUDGET_OPTIONS = (250, 500, 750, 1000, 1500, 2000, 3000)
# Names shown in the interface; the code ids stay internal (as in the thesis report).
STRATEGY_NAMES = {"SEC+H": "Section+Heading", "SEC": "Section", "P": "Paragraph",
                  "F": "Fixed-size", "SEM": "Semantic"}
STRATEGY_HELP = {
    "SEC+H": "Section-aware chunks with a 'title > section' heading prefix (best evaluated)",
    "SEC": "Paragraphs merged within one section, never crossing sections",
    "P": "One chunk per paragraph",
    "F": "Fixed 128-token windows over the plain text (baseline)",
    "SEM": "Semantic breakpoints between sentences, ignoring sections",
}

st.set_page_config(page_title="Paper QA", page_icon=":page_facing_up:", layout="wide")


# --- shared resources (loaded once per server process) ----------------------------


@st.cache_resource(show_spinner="Loading the embedding model...")
def _retriever() -> DenseRetriever:
    retriever = DenseRetriever(cache=EmbeddingCache(CACHE_DIR / "embeddings"))
    retriever.embedder  # noqa: B018 - load the model now, not during the first question
    return retriever


@st.cache_resource
def _parsed_cache() -> ParsedCache:
    return ParsedCache(CACHE_DIR / "parsed")


@st.cache_resource
def _llm_client(api_key: str) -> DeepSeekClient:
    return DeepSeekClient(api_key, cache=LLMCache(CACHE_DIR / "llm" / "requests.sqlite"))


def _api_key() -> tuple[str | None, str | None]:
    """``(key, None)`` or ``(None, message)``; checked on every rerun."""
    try:
        return load_api_key(ENV_FILE), None
    except MissingAPIKeyError as exc:
        return None, str(exc)


# --- text helpers -----------------------------------------------------------------

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~$])")


def md(text: str) -> str:
    """Paper text as literal Markdown (no emphasis, links or LaTeX from ``$``)."""
    return _MD_SPECIAL.sub(r"\\\1", text)


# --- session state ----------------------------------------------------------------

state = st.session_state
state.setdefault("upload_digest", None)  # hash of the last processed upload (even if it failed)
state.setdefault("upload_error", None)
state.setdefault("paper", None)  # paper_qa.LoadedPaper
state.setdefault("index", None)  # paper_qa.PaperIndex for the current strategy
state.setdefault("history", [])  # list[paper_qa.PaperAnswer]


def _reset_paper() -> None:
    state.paper, state.index, state.upload_error, state.history = None, None, None, []


def _process_upload(data: bytes, filename: str, strategy: str) -> None:
    """Parse, chunk and index a new upload; it replaces the current paper and its history."""
    _reset_paper()
    state.upload_digest = file_hash(data)
    with st.status(f"Processing {filename}...", expanded=True) as status:
        try:
            st.write("Parsing the PDF (layout analysis with Docling)...")
            paper = paper_qa.load_paper(data, filename, cache=_parsed_cache())
            st.write(f"Found {paper.num_sections} sections and "
                     f"{paper.document.num_paragraphs} paragraphs.")
            st.write(f"Chunking with {STRATEGY_NAMES[strategy]} and embedding the chunks...")
            index = paper_qa.build_index(paper, strategy, _retriever(), counter=default_counter())
        except ParseError as exc:
            state.upload_error = f"The paper could not be read: {exc}"
            status.update(label=f"Could not read {filename}", state="error", expanded=False)
            return
        except Exception as exc:  # noqa: BLE001 - never crash on a bad upload
            state.upload_error = (f"The paper could not be read: unexpected "
                                  f"{type(exc).__name__}: {exc}")
            status.update(label=f"Could not read {filename}", state="error", expanded=False)
            return
        state.paper, state.index = paper, index
        status.update(label=f"Ready: {len(index.chunks)} {STRATEGY_NAMES[strategy]} chunks",
                      state="complete",
                      expanded=False)


def _reindex(strategy: str) -> None:
    with st.spinner(f"Re-chunking and re-indexing the paper with {STRATEGY_NAMES[strategy]}..."):
        state.index = paper_qa.build_index(state.paper, strategy, _retriever(),
                                           counter=default_counter())


# --- rendering ---------------------------------------------------------------------


def _render_evidence_text(evidence: paper_qa.Evidence) -> None:
    if evidence.prefix:
        st.caption(f"Heading prefix: {evidence.prefix}")
    st.markdown(md(evidence.text))
    if evidence.truncated:
        st.caption(f"Cut to fit the token budget ({evidence.n_tokens} tokens shown).")


def _render_answer(answer: paper_qa.PaperAnswer, show_retrieved: bool) -> None:
    with st.chat_message("user"):
        st.markdown(md(answer.question))
    with st.chat_message("assistant"):
        st.markdown(f"**{md(answer.labelled_answer())}**")
        st.caption(f"{STRATEGY_NAMES[answer.strategy]}, budget {answer.budget} tokens, "
                   f"{len(answer.evidence)} chunks retrieved"
                   + (" (cached answer)" if answer.cached else ""))
        if answer.answer == UNANSWERABLE:
            st.caption("The retrieved text does not answer this question.")
        for evidence in answer.cited_evidence():
            with st.expander(f"[{evidence.number}] {evidence.section_label}"):
                _render_evidence_text(evidence)
        if answer.invalid:
            st.caption(f"Ignored citation(s) to missing blocks: "
                       f"{', '.join(f'[{n}]' for n in answer.invalid)}")
        if show_retrieved:
            with st.expander(f"All {len(answer.evidence)} retrieved chunks (rank order)"):
                for evidence in answer.evidence:
                    cited = " (cited)" if evidence.number in answer.cited else ""
                    st.markdown(f"**[{evidence.number}] {md(evidence.section_label)}** "
                                f"· score {evidence.score:.3f} · {evidence.n_tokens} tokens{cited}")
                    _render_evidence_text(evidence)
                    st.divider()


# --- sidebar ----------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    strategy = st.selectbox(
        "Chunking strategy",
        paper_qa.STRATEGIES,
        index=paper_qa.STRATEGIES.index(paper_qa.DEFAULT_STRATEGY),
        format_func=lambda s: (f"{STRATEGY_NAMES[s]} (default)" if s == paper_qa.DEFAULT_STRATEGY
                               else STRATEGY_NAMES[s]),
        help="Changing the strategy re-chunks and re-indexes the current paper.",
    )
    st.caption(STRATEGY_HELP[strategy])
    budget = st.select_slider("Retrieval budget (tokens)", BUDGET_OPTIONS,
                              value=paper_qa.DEFAULT_BUDGET,
                              help="Chunks are added in rank order until this many tokens.")
    show_retrieved = st.toggle("Show retrieved chunks", value=False,
                               help="List every retrieved chunk with its score under each answer.")
    st.divider()
    st.caption(f"Embeddings: bge-base-en-v1.5 · Answers: {DEFAULT_MODEL} "
               f"(prompt v{PROMPT_VERSION}, temperature 0) · PDF parsing: Docling")
    if state.history and st.button("Clear question history"):
        state.history = []
        st.rerun()


# --- main page --------------------------------------------------------------------

st.title("Paper QA")
st.caption("Upload one research paper (PDF) and ask questions about it. Answers cite the "
           "paper's sections; expand a citation to read the source text.")

api_key, key_error = _api_key()
if key_error:
    st.error(f"**The DeepSeek API key is not configured, so questions are disabled.** {key_error} "
             "Then restart the app.")

uploaded = st.file_uploader("Research paper (PDF)", type=["pdf"])
if uploaded is None:
    if state.upload_digest is not None:
        state.upload_digest = None
        _reset_paper()
else:
    data = uploaded.getvalue()
    if file_hash(data) != state.upload_digest:
        _process_upload(data, uploaded.name, strategy)

if state.upload_error:
    st.error(state.upload_error)
    st.info("Upload another PDF to try again.")

if state.paper is not None and state.index is not None and state.index.strategy != strategy:
    _reindex(strategy)

paper: paper_qa.LoadedPaper | None = state.paper
if paper is not None:
    index = state.index
    st.subheader(paper.title)
    cols = st.columns(3)
    cols[0].metric("Sections", paper.num_sections)
    cols[1].metric("Paragraphs", paper.document.num_paragraphs)
    cols[2].metric(f"{STRATEGY_NAMES[index.strategy]} chunks", len(index.chunks))
    with st.expander("Detected sections"):
        st.markdown("\n".join(f"{i}. {md(name)} ({n} paragraphs)" for i, (name, n)
                              in enumerate(paper_qa.section_overview(paper), start=1)))
    st.success("Ready: ask a question below.")

for past in state.history:
    _render_answer(past, show_retrieved)

if paper is None:
    placeholder = "Upload a paper first"
elif api_key is None:
    placeholder = "Set the DeepSeek API key to ask questions"
else:
    placeholder = "Ask a question about the paper, e.g. Which datasets are used for evaluation?"
question = st.chat_input(placeholder, disabled=paper is None or api_key is None)

if question and paper is not None and api_key is not None:
    with st.spinner("Retrieving evidence and answering..."):
        try:
            result = paper_qa.ask(state.index, question, _llm_client(api_key), budget=budget,
                                  counter=default_counter())
        except LLMError as exc:
            result = None
            st.error(f"The answer could not be generated: {exc}")
    if result is not None:
        state.history.append(result)
        _render_answer(result, show_retrieved)
