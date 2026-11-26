# Parser spike: GROBID vs Docling

Task 5.5 of the plan (design D9). The question: which PDF parser should turn research-paper PDFs into the shared document model for the application (and for RQ4, if it stays in scope)?

**Chosen parser: Docling** (`docling==2.154.0`). The reasons are at the end.

## Setup

| | GROBID | Docling |
|---|---|---|
| Version | 0.9.1, Docker image `grobid/grobid:0.9.1-crf` (1.7 GB on disk) | 2.154.0 (`pip install`) |
| Runs as | Java server in Docker Desktop, REST API on port 8070 | Python library in the same process |
| Models | CRF models only. The `-full` image (14.8 GB, deep-learning models) was not tried, because Docker Desktop here has 8 GB of memory. | Layout and table models, downloaded on first use; OCR turned off (arXiv PDFs are born-digital) |
| Hardware | CPU (in Docker) | RTX 4070 Laptop GPU |
| Dependencies | none in the Python environment | 126 packages. Installed next to the project's pinned stack (`torch==2.14.1+cu130`, `transformers==5.24.1`, `numpy==2.4.6`) without changing any pin; `uv pip check` reports no conflicts. `torchvision` must come from the CUDA index (`0.29.1+cu130`); the PyPI wheel is CPU-only. |

The spike ran in a separate virtual environment, so the project environment is unchanged. To reproduce:

```powershell
docker run -d --rm --name grobid-spike -p 8070:8070 grobid/grobid:0.9.1-crf
uv venv --python 3.11 .venv-spike
uv pip install --python .venv-spike\Scripts\python.exe torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-spike\Scripts\python.exe -e . docling==2.154.0
.venv-spike\Scripts\python experiments/parser_spike.py --papers 5
```

## Method

- **Papers.** Five *validation* papers, evenly spread over the sorted ids, so the test split stays unseen: 1503.00841, 1712.05999, 1904.01548, 1910.06036, 2004.04721. The latest arXiv version of each PDF was downloaded.
- **Adapters.** Prototype adapters in `experiments/parser_spike.py` map each parser's output into the document model (`source = "pdf-parser"`), stopping at the `References` heading.
  - GROBID: TEI title, abstract, body `<div>`s with their `<head>` and `<p>`; figure descriptions go to captions.
  - Docling: `section_header` items start sections; `text`, `paragraph` and `list_item` items become paragraphs; captions go to captions; page headers and footers are dropped.
- **Reference.** The QASPER full text of the same paper. The measures use the coverage function from Level 1 (`min_match = 3`):
  - **Heading recall / precision:** QASPER section headings (last `:::` part) that the parser also found, ignoring numbering and case.
  - **Paragraphs intact:** QASPER paragraphs covered at least 0.8 by a *single* parsed paragraph. This measures paragraph boundaries, which `P`, `SEC` and `SEC+H` depend on.
  - **Text recall:** QASPER paragraphs locatable anywhere in the parsed text (coverage at least 0.5).
  - **Evidence locatable:** gold textual evidence of the paper's questions locatable in the parsed text. This is the RQ4 locatability check (design D10).
  - **Noise:** share of parsed tokens in paragraphs that are not QASPER body text (coverage below 0.5).
  - **Seconds:** parse time per paper, after a warm-up.

## Results

Means over the 5 papers (`results/tables/parser_spike.md` and `.json`):

| Measure | GROBID | Docling |
|---|---:|---:|
| Title correct | 5 / 5 | 5 / 5 (see below) |
| Heading recall | 0.766 | **0.813** |
| Heading precision | 0.773 | **0.836** |
| Paragraphs intact | 0.754 | **0.838** |
| Text recall | 0.883 | **0.927** |
| Evidence locatable | **0.950** | 0.917 |
| Noise (token share) | 0.263 | **0.181** |
| Seconds per paper | **1.6** | 5.5 (2.6-10.6) |

Per paper:

| Paper | Paragraphs intact (G / D) | Evidence locatable (G / D) | Noise (G / D) | Seconds (G / D) |
|---|---|---|---|---|
| 1503.00841 | 0.76 / 0.79 | 1.00 / 1.00 | 0.00 / 0.01 | 1.4 / 2.6 |
| 1712.05999 | 0.80 / 0.86 | 0.75 / 0.75 | 0.19 / 0.16 | 1.5 / 2.6 |
| 1904.01548 | 0.70 / 0.90 | 1.00 / 1.00 | 0.68 / 0.62 | 1.8 / 10.6 |
| 1910.06036 | 0.64 / 0.64 | 1.00 / 0.83 | 0.22 / 0.10 | 1.7 / 4.2 |
| 2004.04721 | 0.87 / 1.00 | 1.00 / 1.00 | 0.22 / 0.02 | 1.8 / 7.3 |

Docling needs a one-time model load per process: 11 s with models cached, 59 s on the very first run, which included the model download. The first GROBID request after the server starts took 11.6 s.

## Observations

- **Title and front matter.** GROBID has a dedicated header model and always found the title, without author lines in the body. Docling labels the paper title as a `section_header`, with the author, affiliation and e-mail lines under it. The adapter takes the first header before `Abstract` as the title and drops the block under it. With that rule, all 5 titles are correct. A few affiliation lines still leak when Docling splits the author block.
- **Reading order.** In 1910.06036 (two columns, with a figure at the top of page 1), Docling placed two introduction paragraphs before the `Abstract` heading, so the front-matter rule dropped them. This is the only drop in Docling's evidence locatability (0.83 on that paper). The real adapter should drop only short author and affiliation lines, not every block before `Abstract`.
- **Paragraph boundaries.** This is Docling's clearest advantage. GROBID merges run-in headings into paragraphs (for example "4 Method Data. We use ...") and sometimes splits or joins paragraphs across columns and pages. Docling keeps more QASPER paragraphs intact (0.84 vs 0.75).
- **Noise.**
  - GROBID turns table cells into body paragraphs (2004.04721: rows of numbers) and keeps footnotes inline.
  - Docling's noise is mostly text inside figures and examples (1910.06036), plus some affiliations.
  - Both include bulleted lists, which QASPER's S2ORC text omits. These lists count as "noise" here, although they are real content.
- **Version mismatch.** For 1904.01548, QASPER has only 10 paragraphs, while the current arXiv version has more than 35. The high noise on that paper (0.6-0.7 for both parsers) is therefore mostly text that is missing from the QASPER version, not parser noise. RQ4 has the same issue, which is why its recall is normalised by locatable evidence (design D10).
- **Headings.** Both parsers miss the same kinds of headings: bold run-in subsection titles (2004.04721) and nested subsections that the PDF does not set as headings. Docling finds more of them.
- **Effort.** GROBID needs Docker Desktop running and a server to manage. Docling is a library call, but brings a large dependency tree and is about 3x slower per paper on the GPU. That is acceptable for a single upload in the app, and for 50-100 papers in RQ4 (a few minutes).

## Decision

**Docling**, because:

1. It preserves paragraph boundaries and headings better. That is exactly the structure that `P`, `SEC` and `SEC+H` use, and what RQ4 tests.
2. It has less noise, and its text recall is higher.
3. The application needs no Docker server. That makes it easier to run for supervisors and examiners, and design D9 already named Docling as the fallback if Docker became a problem.
4. It installs next to the project's pinned dependencies without conflicts.

Accepted costs: slower parsing (about 5 s per paper plus a one-time model load), a large dependency tree, and adapter rules for the title and front matter.

## Consequences for task 9.1 / 10.1

- Add `docling==2.154.0` to `pyproject.toml`, and install `torchvision==0.29.1` from the CUDA index (README setup step), not from PyPI.
- Adapter rules:
  - Take the title from the first `section_header` before `Abstract` when no `title` item exists.
  - Drop only short front-matter lines (author names, affiliations, e-mails) under it.
  - Stop at the `References` heading.
  - Keep `caption` items as captions.
  - Skip page headers and footers.
- Keep the GROBID adapter out of scope. The spike script keeps a prototype in case RQ4 needs a second parser.

## Limitations

- Only 5 papers. The differences are consistent in direction but small, so this is a practical choice, not a parser benchmark.
- arXiv PDF versions can differ from the version in QASPER (see 1904.01548).
- The GROBID deep-learning (`-full`) models were not evaluated.
- The noise measure counts any text missing from QASPER's version, including real lists and appendix-like material before the references.
