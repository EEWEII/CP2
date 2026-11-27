# Structure-Aware RAG over QASPER

Undergraduate thesis project: *Design, Implementation, and Evaluation of Structure-Aware Chunking for Retrieval-Augmented Question Answering over NLP Research Papers*.

The plan (proposal, design, specs, tasks) lives in `openspec/changes/structure-aware-rag-qasper/`.

## Layout

| Path | Contents |
|---|---|
| `src/sarag/` | Core library shared by the experiments and the app |
| `experiments/configs/` | YAML experiment configs |
| `app/` | Streamlit application |
| `tests/` | pytest suite |
| `results/` | Per-run outputs (git-ignored, except `results/tables/` and `results/figures/`) |
| `cache/` | Embedding and LLM caches (git-ignored) |

## Setup (Windows, Python 3.11, CUDA GPU)

```powershell
uv venv --python 3.11 --seed .venv
.venv\Scripts\activate
# 1. PyTorch and torchvision with CUDA first, so pip does not pull the CPU builds from PyPI
#    (torchvision is needed by the Docling PDF parser; the PyPI wheel is CPU-only)
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
# 2. The project and its pinned dependencies
pip install -e ".[dev]"
# 3. Check GPU access
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Put the DeepSeek API key in a git-ignored `.env` file as `DEEPSEEK_API_KEY=...`, or set it as an environment variable.

Docling (the PDF parser, `docling==2.154.0`) downloads its layout models on first use (about a minute); after that, loading them takes about 10 s per process.

## Application

```powershell
streamlit run app/streamlit_app.py
```

See `docs/app.md` for key setup and usage.

## Tests

```powershell
pytest              # fast tests
pytest -m data      # needs the QASPER download
pytest -m model     # loads the bge embedding model
pytest -m pdf       # runs the Docling PDF parser
```

## Third-party code

Answer F1 (`src/sarag/answer_eval.py`) is ported from the official QASPER evaluator in [allenai/qasper-led-baseline](https://github.com/allenai/qasper-led-baseline) (Apache License 2.0). A verbatim copy, used as a test reference, is in `tests/fixtures/official_qasper_evaluator.py`.
