# Proposal

## Why

Retrieval-augmented question answering (RAG) over research papers usually splits documents into fixed-size chunks and ignores how papers are organised (title, sections, paragraphs). That can cut evidence in half or mix unrelated content in one chunk. This project is an undergraduate thesis titled *Design, Implementation, and Evaluation of Structure-Aware Chunking for Retrieval-Augmented Question Answering over NLP Research Papers*. It tests on QASPER whether structure-aware chunking improves evidence retrieval and answer quality. It then turns the best strategy into a single-paper QA system for students, teachers, and researchers.

QASPER suits this well. It has 1,585 NLP papers with section and paragraph structure, 5,049 questions, and paragraph-level evidence annotations. Retrieval quality can therefore be measured directly, not only through final answers.

### Research questions

- **RQ1**: With the same retrieval token budget, does structure-aware chunking recall more gold evidence than structure-agnostic chunking?
- **RQ2**: Do retrieval gains carry over to end-to-end Answer F1? Do they hold across answer types (extractive, abstractive, yes/no, unanswerable)?
- **RQ3**: Which structural signals matter most: paragraph boundaries, section boundaries, or section-heading context?
- **RQ4** (kept at the week-2 checkpoint): How much of the advantage remains when structure comes from a real PDF parser instead of QASPER's curated full text?

## What Changes

The project starts from an empty repository. Everything below is new.

- **Core library** (Python): one shared document model, five chunking strategies, dense and BM25 retrieval, and DeepSeek-based answer generation that returns section/paragraph citations. The experiments and the application both use it.
- **Chunking strategies**:
  - Structure-agnostic baselines:
    - `F`: fixed-size with overlap.
    - `SEM`: semantic chunking based on embedding similarity.
  - Structure-aware strategies:
    - `P`: one paragraph per chunk.
    - `SEC`: paragraphs merged up to a target length, never crossing a section boundary.
    - `SEC+H`: `SEC` with a "Title > Section" heading prefix.
- **Experiment harness on QASPER**:
  - Level 1: retrieval evaluation (evidence recall@k, MRR) under fixed token budgets.
  - Level 2: end-to-end evaluation (official-style Answer F1, broken down by answer type), with *no-context* and *oracle-evidence* reference points.
  - Parameters are tuned on the validation split only. The test split is used for final reported numbers.
- **Single-paper QA application** (Streamlit): upload a PDF, parse it into structure, chunk and index it, ask questions, and get answers whose citations link back to the source section and paragraph.
- **Reproducibility**: config-driven runs, cached LLM requests and responses, and saved per-question results.

### Priorities

| Priority | Scope |
|---|---|
| MUST | Core library, 5 chunkers, dense retrieval, DeepSeek generation, Level 1 + Level 2 experiments with no-context/oracle, Streamlit app with citations |
| SHOULD | BM25 comparison, per-answer-type analysis, RQ4 parser robustness on a 50-100 paper test subset (retrieval level only). RQ4 was kept at the end-of-week-2 checkpoint (`docs/decisions.md`). |
| COULD | None left: hierarchical small-to-big chunking (`HIER`) and LLM-as-judge for abstractive answers were moved to future work on 2026-11-30 (tasks, group 13). |
| FUTURE WORK | Multi-paper knowledge base, figure/table-aware chunking, hybrid retrieval, `HIER`, LLM-as-judge for abstractive answers |

### Out of scope

- Multi-paper or cross-corpus retrieval in the application.
- User studies or questionnaires. The application is evaluated through case demonstrations and functional tests.
- Running local LLMs for generation. Generation uses the DeepSeek API only; the local GPU is used for embeddings.
- Fine-tuning retrievers or generators.

## Capabilities

### New Capabilities

- `paper-parsing`: Turns a research-paper PDF, or a QASPER record, into the shared structured document model (title, sections, paragraphs, captions).
- `chunking`: Splits structured documents into retrievable chunks using a named strategy (`F`, `SEM`, `P`, `SEC`, `SEC+H`), keeping section/paragraph provenance on every chunk.
- `retrieval`: Indexes chunks and returns ranked chunks for a question under a top-k or token-budget limit (dense and BM25).
- `answer-generation`: Produces a concise, QASPER-compatible answer from retrieved chunks, with citations to source sections/paragraphs and cached LLM calls.
- `qasper-evaluation`: Runs configured experiments on QASPER splits and reports retrieval metrics, Answer F1 by answer type, and reference baselines.
- `paper-qa-app`: Streamlit interface for uploading a single paper, asking questions, and inspecting cited evidence.

### Modified Capabilities

None. No specs exist yet.

## Impact

- **New codebase**: core library, experiment scripts/configs, Streamlit app, and tests. All code, documentation, UI, and the thesis are in English.
- **Dependencies**:
  - QASPER from Hugging Face (`allenai/qasper`, CC BY 4.0).
  - An embedding model (default `bge-base-en-v1.5`) running on the local RTX 4070 Laptop GPU (8 GB).
  - A BM25 library.
  - The DeepSeek API (needs an API key; cost is expected to be small and kept low through caching).
  - A PDF parser chosen by a short spike between GROBID (Docker) and Docling: Docling (`docling`, run on the local GPU), see `docs/parser-spike.md`.
  - `matplotlib` for the thesis plots, and Playwright (development only) to capture the app case-study screenshots.
- **Timeline**: about four weeks, with a checkpoint at the end of week 2 that decides whether RQ4 stays in scope.
