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
| `results/` | Per-run outputs (git-ignored, except `results/tables/`) |
| `cache/` | Embedding and LLM caches (git-ignored) |

## Setup (Windows, Python 3.11, CUDA GPU)

```powershell
uv venv --python 3.11 --seed .venv
.venv\Scripts\activate
# 1. PyTorch with CUDA first, so pip does not pull the CPU build from PyPI
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
# 2. The project and its pinned dependencies
pip install -e ".[dev]"
# 3. Check GPU access
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Put the DeepSeek API key in a git-ignored `.env` file as `DEEPSEEK_API_KEY=...`, or set it as an environment variable.

## Tests

```powershell
pytest
```

## Third-party code

Answer F1 (`src/sarag/answer_eval.py`) is ported from the official QASPER evaluator in [allenai/qasper-led-baseline](https://github.com/allenai/qasper-led-baseline) (Apache License 2.0). A verbatim copy, used as a test reference, is in `tests/fixtures/official_qasper_evaluator.py`.
