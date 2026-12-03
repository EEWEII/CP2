# Paper QA application

A Streamlit web app for asking questions about one research paper. You upload a PDF,
the app parses it into sections and paragraphs, and it answers questions with citations
to the paper's sections. It uses the same library code (`src/sarag/`) as the experiments,
with the best evaluated configuration as the default (design D11).

```
upload PDF -> Docling parsing (cached by file hash) -> SEC+H chunks (target 128)
           -> bge embeddings (GPU, cached) -> question -> dense retrieval, 1000-token budget
           -> DeepSeek answer (prompt v2, temperature 0) with [n] citations
```

The pipeline is in `src/sarag/paper_qa.py`; `app/streamlit_app.py` only draws the page.

## Setup

1. Set up the environment as described in the README (Python 3.11 `.venv`, CUDA
   PyTorch and torchvision, then `pip install -e ".[dev]"`).
2. Set the DeepSeek API key, in either of these ways:
   - a git-ignored `.env` file in the project root with this line:
     ```
     DEEPSEEK_API_KEY=sk-...
     ```
   - or an environment variable, for example in PowerShell:
     ```powershell
     $env:DEEPSEEK_API_KEY = "sk-..."
     ```
   The environment variable takes precedence over `.env`. The key is only sent to the
   DeepSeek API. It is never written to the caches or shown on the page.

## Run

From the project root:

```powershell
.venv\Scripts\activate
streamlit run app/streamlit_app.py
```

Streamlit prints a local URL (by default <http://localhost:8501>) and opens it in the
browser. Add `--server.headless true` if you do not want a browser window to open.

The first upload in a server process takes longer. The bge embedding model and the
Docling layout models load once (about 10-20 s), and Docling then parses the PDF on the
GPU (a few seconds to about a minute, depending on the length). Later uploads of the
same file use the parse cache in `cache/parsed/`. Chunk embeddings are cached in
`cache/embeddings/`, and LLM answers in `cache/llm/requests.sqlite`. These are the same
caches the experiments use, so asking the same question about the same paper again
costs no API call.

## Using the app

- **Upload.** Choose one PDF. A progress panel shows parsing, chunking and embedding.
  Then the page shows the paper title, the number of detected sections and paragraphs,
  and the number of chunks. "Detected sections" lists the section names. A new upload
  replaces the paper and clears the question history. If a file cannot be read (not a
  PDF, a damaged file, or a scanned PDF without a text layer, since OCR is off), the
  app shows a message and you can upload another file.
- **Ask.** Type a question in the box at the bottom. The answer shows each citation
  with its section, for example `3857 speech segments [1: 3 Data set]`. Expand a
  citation to read the full text of the cited chunk with its section name. For `SEC+H`
  chunks, the heading prefix is shown separately. If the last chunk was cut to fit the
  budget, the app says so. The answer is `Unanswerable` when the retrieved text does
  not contain the answer. Questions and answers are kept in order for the current paper.
- **Sidebar.**
  - *Chunking strategy*: Section+Heading (`SEC+H`, default), Section (`SEC`), Paragraph
    (`P`), Fixed-size (`F`) and Semantic (`SEM`), with the tuned parameters from
    `experiments/configs/final/`. The page shows the names; the code ids stay internal. Changing it re-chunks and re-indexes
    the current paper, and later answers use the new chunks. Earlier answers keep the
    strategy they were made with, which is shown under each answer.
  - *Retrieval budget*: tokens of paper content given to the model (default 1000).
  - *Show retrieved chunks*: lists every retrieved chunk under each answer, in rank
    order, with its score, section name and token count. Cited chunks are marked.

If no API key is configured, the page shows a message explaining how to set it, and the
question box is disabled. Set the key as described above and restart the app.

## Tests

```powershell
pytest tests/test_paper_qa.py tests/test_app.py   # pipeline (fake parser and LLM) and page defaults
pytest -m pdf tests/test_paper_qa.py              # the pipeline on a PDF parsed by Docling
```

`tests/test_app.py` uses Streamlit's `AppTest`. It checks the sidebar defaults and the
missing-key state (message shown, question box disabled). `AppTest` cannot simulate file
uploads, so the upload flow was checked separately (task group 10) with the real
pipeline.
