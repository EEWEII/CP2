# Design

## Context

- The repository starts empty, apart from OpenSpec. See `proposal.md` (Why, What Changes) for motivation, research questions, and priorities.
- **Data.** QASPER (`allenai/qasper` on Hugging Face) has one record per paper with these fields. It is read from the dataset's auto-converted parquet branch (`refs/convert/parquet`), pinned to a fixed commit, because the main branch only ships a loading script that current `datasets` no longer runs.
  - `title`, `abstract`
  - `full_text.section_name[]` and `full_text.paragraphs[][]` (paragraphs grouped by section)
  - `figures_and_tables[]` (`caption`, `file`)
  - `qas[]`, where each answer has `unanswerable`, `extractive_spans`, `yes_no`, `free_form_answer`, `evidence`, and `highlighted_evidence`

  Textual `evidence` entries are usually whole paragraphs (92% match a body paragraph exactly). The rest are paragraph fragments and, in 488 cases (about 4%), section headings. Figure/table evidence starts with `FLOAT SELECTED`. Splits: train 888 papers / 2,593 questions, validation 281 / 1,005, test 416 / 1,451.
- **Task setting.** Every QASPER question is about one known paper, so retrieval is *within a single paper*. That matches the application, which answers questions about one uploaded PDF.
- **Hardware.** RTX 4070 Laptop GPU (8 GB VRAM), i9-14900HX, 16 GB RAM, Windows 11. Generation uses the DeepSeek API.
- **Language.** All code, docs, UI, prompts, and thesis text are in English.
- **Time.** About four weeks.

## Goals / Non-Goals

**Goals:**
- A single core library used by both the experiment harness and the Streamlit app, so the best strategy in the experiments is exactly the one the app uses.
- A fair comparison of chunkers: equal token budgets, one tokenizer, and one coverage definition for every strategy.
- Fully reproducible runs: YAML configs, fixed seeds, cached embeddings and LLM calls, and saved per-question outputs.
- Retrieval metrics (Level 1) that need no LLM, so they are cheap to run over the full matrix.

**Non-Goals:**
- A vector database or server infrastructure. Each paper yields at most a few hundred chunks, so in-memory search is enough.
- Retrieval across the whole corpus. That is future work.
- Matching state-of-the-art QASPER scores. The aim is a controlled comparison of chunkers.
- Figure/table content understanding. Captions are kept in the document model but are not chunked specially.

## Decisions

### D1. Architecture: one core package, two consumers

```
                +---------------------------------------------+
                |                 src/sarag/                  |
                |  document | parsing | chunking | retrieval  |
                |  generation | evaluation | cache | config   |
                +-----------+-------------------+-------------+
                            |                   |
              +-------------v--------+   +------v-----------------+
              | experiments/         |   | app/streamlit_app.py   |
              |  configs/*.yaml      |   |  upload -> parse ->    |
              |  run_retrieval.py    |   |  chunk -> retrieve ->  |
              |  run_e2e.py          |   |  answer + citations    |
              |  analyze.py          |   +------------------------+
              +----------------------+
```

Proposed layout:

- `src/sarag/`: the core package
- `experiments/`: configs and run scripts
- `app/`: the Streamlit app
- `tests/`
- `results/`: per-run outputs (git-ignored, except the summary tables in `results/tables/` and the figures in `results/figures/`)
- `cache/`: embeddings and LLM calls (git-ignored)

*Alternative considered:* separate code for experiments and the app. Rejected because the two copies could drift, and the thesis could no longer claim that the evaluated method is the one deployed.

### D2. Shared document model

```
Document(id, title, sections: [Section], captions: [str], source: "qasper" | "pdf-parser" | "plaintext")
Section(index, name, paragraphs: [Paragraph])
Paragraph(section_index, index, text)
Chunk(id, doc_id, strategy, index, text, prefix, n_tokens, provenance: [(section_index, paragraph_index, char_start, char_end)])
```

`embed_text = prefix + "\n" + text`, or just `text` when there is no prefix.

- The abstract becomes section 0, named `Abstract`.
- `source` is `pdf-parser` for parser output (Docling, chosen in the D9 spike). The parser and its version are recorded in the run config, not in the label. Parsed documents in RQ4 get the id `<paper id>@<source>` (for example `1503.00841@pdf-parser`), so their chunk ids and embedding-cache entries stay apart from the QASPER document's.
- `embed_text` can differ from `text`. For example, `SEC+H` adds a heading prefix that is embedded but not counted as paper content.
- Joining the provenance span texts with a blank line (`\n\n`) gives `text` exactly. A span with `paragraph_index = -1` points into the section heading (`Section.name`), because `F` and `SEM` chunks contain heading lines.
- Provenance lets the app show exact source locations and lets evaluation trace chunks back to paragraphs.

### D3. Chunking strategies

All lengths use the tokenizer of the embedding model (`bge-base-en-v1.5`) and count content tokens, without special tokens. The model reads at most 512 input tokens, and `[CLS]`/`[SEP]` take 2 of them, so a chunk's embedded text holds at most **510** content tokens. "Cap" below means this limit. The table gives the library defaults, set before tuning; the tuned values used for every test run and for the app follow the table.

| Id | Input view | Rule | Library defaults |
|---|---|---|---|
| `F` | Linearised text: headings appear as plain lines, as in naive PDF-to-text | Sliding window over tokens. A window that starts or ends inside a word can re-tokenise 1-2 tokens longer (max 258 at size 256 on validation). The recounted length is used everywhere else. At size 510 such a window can reach 511 tokens, which the chunker refuses, so tuning stops at size 500. | 256 tokens, overlap 50 |
| `SEM` | Same linearised text | Split into sentences, embed them with the same bge model, and break where the cosine distance between adjacent sentences is above a configured percentile of the document's adjacent distances. Hard cap of 510 tokens. | Percentile 95, cap 510 |
| `P` | Structured | One paragraph per chunk. Paragraphs over 510 tokens are split at sentence boundaries. | - |
| `SEC` | Structured | Merge consecutive paragraphs *within one section* until reaching the target length. Never cross a section boundary. Never split a paragraph unless it is longer than the cap. In each section the cap is 510 minus the length of that section's `SEC+H` prefix, so `SEC` and `SEC+H` share boundaries and the `SEC+H` embedded text still fits. | Target 256, cap 510 |
| `SEC+H` | Structured | `SEC`, with `embed_text = "{title} > {section_name}\n{text}"`. The prefix is also shown to the generator. Nested section names are written as `Title > Method > Encoder`. | Same as `SEC` |
| `HIER` (future work) | Structured | Retrieve on `P` chunks, then expand each hit to its `SEC` parent within the budget. Not implemented: moved to future work on 2026-11-30, because `SEC` and `P` barely differ on test (D7). | - |

**Tuned values** (task 8.1, frozen in `experiments/configs/final/`, source `results/tables/tuning_validation.md`): `F` size 128, overlap 0; `SEM` percentile 70; `SEC` and `SEC+H` target 128; caps stay at 510. The library defaults are left unchanged, so earlier validation runs stay reproducible. Test configs and the app name the tuned values explicitly.

- **Linearised view** (`F`, `SEM`): each section heading is a line of its own, followed by its paragraphs, and blocks are joined by a blank line. A nested heading shows only its last `:::` part (`Encoder`), as a PDF would. The paper title is not included, consistent with the `SEC+H` prefix not counting as paper content.
- **Sentences** are split by a rule-based splitter that handles abbreviations, initials, and decimals. A single sentence over the cap is cut into token windows.

The baselines get the same body text, but without structural boundaries. That isolates *use of structure* as the variable under test.

`SEC+H` vs `SEC` is the ablation for heading context (RQ3). `P` vs `SEC` is the ablation for section-level merging.

### D4. Retrieval and the token budget

- **Dense.** `BAAI/bge-base-en-v1.5` on the GPU. The bge query instruction (`Represent this sentence for searching relevant passages: `) is added to the question only, not to chunks. Embeddings are normalised and scored by cosine similarity in NumPy, one paper at a time. Ties are broken by document order (chunk index), for both methods.
- **Embedding cache.** Chunk embeddings are cached on disk by `(strategy, params_hash, doc_id)`, under a directory for the embedding model and revision: `cache/embeddings/<model@revision>/<strategy>/<params_hash>/<doc_id>.npz`. Each entry also stores a SHA-256 fingerprint of the embedded texts. If the texts no longer match, for example after a chunker code change with unchanged parameters, the embeddings are recomputed, so a stale entry is never used.
- **BM25 (SHOULD).** `rank_bm25` `BM25Okapi` with its defaults (k1 = 1.5, b = 0.75, epsilon = 0.25) on lower-cased word tokens of `embed_text`. Its IDF is zero for a term found in exactly half of a paper's chunks. This only matters for papers with very few chunks.
- **Token budget (primary).** Take chunks in rank order until the budget *B* is reached, and truncate the last chunk so the total is exactly *B* tokens. The cut falls at the end of a token in the chunk's original tokenisation, and the truncated chunk records that token count. If the cut falls inside a word, re-tokenising the shorter text on its own can give 1-2 tokens more or fewer; the budget is defined on the original tokens. A truncated chunk keeps its id and prefix, and its provenance is cut to match its text. Level 1 uses *B* in {500, 1000, 2000}. Level 2 uses *B* = 1000.
- **Top-k** results (k in {1, 3, 5}) are reported as secondary numbers only.

*Why a budget instead of top-k:* larger chunks raise recall under top-k simply because they include more text, so top-k alone would reward chunk size rather than chunk quality.

### D5. Evidence coverage, one definition for every setting

- For each gold textual evidence paragraph *e*, normalise *e* and every retrieved chunk the same way: Unicode NFKC, lower-case, and word tokens (`\w+`, so whitespace and punctuation are dropped).
- Coverage is `cov(e) = |tokens of e matched in retrieved text| / |tokens of e|`.
  - Matched tokens are counted with sequence alignment (`difflib.SequenceMatcher`-style matching blocks).
  - Each chunk is aligned against *e* separately, and the matched positions are combined across chunks.
  - Only matching blocks of at least `min_match` consecutive tokens count (default 3, configurable per run). Without this, scattered function words add up across chunks: on validation, the retrieved text of an unrelated paper gave a mean coverage of 0.25 at `min_match = 1`, and 27-32% of evidence paragraphs reached 0.3. At `min_match = 3` that mean is 0.01. The share of evidence retrieved at tau = 0.5 falls from 0.63 to 0.53 for `F` and from 0.71 to 0.64 for `SEC+H`, and changes little beyond that (0.52 and 0.63 at `min_match = 5`).
- *e* counts as **retrieved** when `cov(e) >= tau`, with `tau = 0.5` by default and a sensitivity check at 0.3 and 0.8.
- Metrics per question:
  - **Evidence Recall@B**: fraction of gold evidence paragraphs retrieved.
  - **Any-Hit@B**: at least one evidence paragraph retrieved.
  - **MRR**: rank of the first chunk that alone covers any evidence paragraph to at least `tau`.
- **Multiple annotators.** Compute the metrics per annotator and take the maximum, as the official evaluator does for answers. Annotators who marked the question unanswerable, or have no textual evidence left after heading removal, are left out of the maximum.
- **Section-heading evidence.** A textual evidence entry is a heading if, after trimming whitespace and a trailing colon, it equals one of the paper's section names or the last `:::` part of one. Heading entries are removed from the evidence used for Level 1, and the number removed is reported.
- **Excluded from Level 1:** unanswerable questions, questions whose answering annotators gave no evidence at all (`no_evidence`), questions with only `FLOAT SELECTED` evidence, and questions whose remaining evidence is only headings (possibly alongside `FLOAT SELECTED` entries). Excluded counts are reported for each reason. On validation: 60 unanswerable, 18 no-evidence, 35 figure/table-only, and 4 heading-only, leaving 888 of 1,005 questions.

*Why remove heading evidence:* `F` and `SEM` see headings as plain lines in the linearised text, but `SEC` and `SEC+H` content contains no headings, and the `SEC+H` prefix is not counted. Keeping heading evidence would favour the structure-agnostic baselines by construction. It touches 45 validation and 87 test questions.

*Known edge cases (recorded, not fixed).* Heading detection strips a trailing colon from the evidence entry but not from section names, so heading entries whose section name itself ends in `:` are kept as evidence (9 entries, all in test paper 2004.02214). Evidence fragments shorter than `min_match` tokens (such as `BIBREF33`) can never reach `tau`. Together these are 18 unique entries in 10 of the 1,309 evaluated test questions (under 1%). They count as misses in the frozen Level 1 test runs, equally for every strategy. The code is left unchanged so those runs stay valid; the thesis lists this as a limitation. In RQ4 they are the unlocatable evidence of the QASPER source (D10).

*Why alignment rather than paragraph ids:* `F` and `SEM` chunks cross paragraph boundaries, and RQ4 parsed text has different paragraph boundaries. Text alignment gives one metric that works for every strategy and every source of structure.

### D6. Answer generation

- **Model.** DeepSeek through its OpenAI-compatible API, with the model name in config (default `deepseek-chat`) and `temperature = 0`.
- **Context.** Numbered context blocks `[1]..[n]`. Each block carries `section_name` and the chunk text.
- **Prompt contract**, which keeps Answer F1 meaningful:
  - Answer yes/no questions with exactly `Yes` or `No`. Answer `No` when the context shows that the paper does not do or contain what is asked; in QASPER, `No` often means exactly that.
  - Output exactly `Unanswerable` only when the context does not answer the question at all.
  - Otherwise give the shortest answer that works, preferably copied from the context, combining blocks when the answer is spread over several.
  - Cite blocks as `[n]`. Citations are stripped before scoring.
- **Clean answer.** Citation markers are removed and whitespace is trimmed. A bare yes/no/unanswerable answer with other casing or trailing punctuation (`No.`) becomes the exact form (`No`). The official F1 normalisation ignores this difference, so scores are unchanged.
- **Prompt versions.** The prompt has a version number, recorded in every run config. In the 20-question smoke test (task 6.5), version 1 answered `Unanswerable` to 4 of 5 yes/no questions, including one whose evidence was in the context. Version 2 adds the `No` rule above: 3 of 5 correct, with answers of 4.35 words on average vs 10.24 for gold. The prompt is not tuned further on the smoke sample. Any further revision is decided on the Answer F1 of the 50-question validation run (task 7.3), and the prompt is frozen before the test runs. **Frozen at version 2** (2026-11-27), after that run (`results/tables/level2_prompt_check_validation.md`): Answer F1 0.524, with 32% `Unanswerable` answers. Of the 10 `Unanswerable` answers to questions that every annotator answered, 6 had no gold evidence in the retrieved context (a retrieval miss, not a prompt fault), 3 asked about something the paper does not mention (gold `No` or `None`), and 1 was a plain over-abstention. A version 3 rule ("not mentioned means `No`") was not adopted: it rests on 3 questions, and it would also turn retrieval misses into `No`. The chunkers are compared under the same prompt, so this choice does not favour any strategy.
- **Cache.** Key is `sha256(model, messages, params)`. Requests and responses are stored in SQLite under `cache/`. Runs can resume after interruption and use limited concurrency. Runs share the cache, so a prompt identical to one from an earlier run reuses its response. On test, 616 `SEC` questions got exactly the same prompt as under `P` (at target 128 many `SEC` chunks are a single paragraph), and no-context reuses responses for repeated question wordings. A run can therefore make fewer API calls than it has questions. With temperature 0 the reused response is the one a new call is meant to give, so this favours no strategy.
- **API key.** Read from the `DEEPSEEK_API_KEY` environment variable or a git-ignored `.env` file.

### D7. Answer evaluation

- Use the official QASPER answer-F1 logic: SQuAD-style normalisation, token F1, and the maximum over annotators. `Yes`, `No`, and `Unanswerable` are treated as strings. The official evaluator from `allenai/qasper-led-baseline` is vendored or ported, with attribution, so scores can be compared with published numbers.
- Report the overall score and a breakdown by gold answer type: extractive, abstractive, yes/no, unanswerable.
- **Reference points:**
  - *No-context*: the question only, without the paper title. Measures parametric knowledge and possible contamination.
  - *Oracle*: the union of the answering annotators' textual evidence, without a budget. `FLOAT SELECTED` and section-heading entries are removed, as in Level 1, and paragraphs are given in document order. A question with only figure/table evidence gets an empty context. This is the upper bound.
- **Significance.** Paired bootstrap (1,000 resamples over questions) for key pairs, such as `SEC+H` vs `F` and `SEC` vs `P`, with 95% confidence intervals.
  **Results** (task 11.2, `results/tables/significance_test.md`; key pairs `SEC+H` vs `F`, `SEC` vs `P`, `SEC+H` vs `SEC`, `SEC+H` vs `SEM`, on Level 1 dense at B in {500, 1000, 2000} and BM25 at B = 1000, and on Level 2 Answer F1; 52 comparisons, intervals not corrected for multiple comparisons):
  - `SEC+H` beats `F` and `SEM` on every Level 1 setting (one exception: `F` Any-Hit@2000, CI touching 0) and on Answer F1 (+0.021 vs `F`, 95% CI [+0.004, +0.038]; +0.016 vs `SEM`).
  - `SEC+H` vs `SEC` (heading context): significant on every Level 1 setting, not on Answer F1 (+0.009, CI [-0.004, +0.023]).
  - `SEC` vs `P` (section merging): essentially no difference; only dense Recall@1000 (+0.010) and Answer F1 (+0.008, lower bound at 0) are just significant, and BM25 Any-Hit favours `P`.
- **Answer-metric limitation.** Answer F1 is the only answer metric. It does not credit paraphrases or abbreviations: in the integration check (D11) the answer `GRU` for the gold *Gated Recurrent Units* scored 0.11, and abstractive questions have the lowest F1 (`SEC+H` 0.232 on test). An LLM-as-judge score was planned as a COULD item and moved to future work on 2026-11-30. The chunkers are compared under the same metric, so this affects the absolute scores, not which strategy ranks higher; the thesis states it as a limitation.

### D8. Experiment matrix and protocol

```
Level 1 (local, cheap):  {F, SEM, P, SEC, SEC+H} x {dense, BM25} x B in {500, 1000, 2000}
Level 2 (DeepSeek):      {F, SEM, P, SEC, SEC+H} x dense x B = 1000  +  no-context  +  oracle
```

- Tune on validation: `F` size/overlap, the `SEM` percentile, and the `SEC` target, each from a small grid using Level 1 Evidence Recall@1000 (task 8.1, `experiments/configs/tuning/grid.yaml`).
  - Grids: `F` size {64, 128, 256, 384, 500} x overlap {0, 50, 100}, skipping points with overlap >= size; `SEM` percentile {50, 70, 80, 90, 95}; `SEC` target {64, 128, 192, 256, 384, 510}. `SEC+H` takes the `SEC` target, because the two share boundaries. `P` has no tunable parameter.
  - Selection: the highest Evidence Recall@1000 at tau = 0.5 with dense retrieval; a tie keeps the earlier grid point.
  - The value 64 was added after the first pass had `F`'s best point at the small end of the grid. Every chosen point lies inside its grid (D3, tuned values).
- Freeze the configs, then run on test once.
- Every run writes:
  - `results/<run_id>/config.yaml`
  - `per_question.jsonl`: retrieved chunk ids, ranks, scores and lengths; for every evidence entry, its matching blocks in each retrieved chunk, so metrics at any threshold or cut can be recomputed without retrieval; for Level 2, answers and scores
  - `summary.json`
- Each Level 1 run uses one budget *B* and also reports top-k cuts (k in {1, 3, 5}) taken from the same ranking.
- A run marked `tuning: true` is refused unless its split is validation. The Level 1 and Level 2 runners share this check.
- `experiments/analyze.py` builds the thesis tables and plots from these files only (task 11.1). It finds each run by the `name` of its frozen config in `experiments/configs/final/` and `rq4/` (latest completed run), lists the source run ids in every table and in `results/tables/analysis_sources.json`, and writes Markdown + JSON tables to `results/tables/` and PNG figures to `results/figures/`. Reruns are byte-identical (no timestamps, fixed bootstrap seed, PNG without software metadata).
- **Reproducibility check** (task 12.2). A frozen config rerun from scratch with the caches must reproduce every metric field of the original `summary.json` exactly. Run bookkeeping (`run_id`, `seconds`, cache counters, `api_calls`) is expected to differ and is not compared. Done for `SEC+H` dense B = 1000 at Level 1 and Level 2: all metrics are identical, and the Level 2 rerun made no API call.
- `experiments/qualitative_examples.py` selects 3-5 examples by a fixed rule, not by hand (task 11.3): for each contrast *a* vs *b*, test questions where *a* beats *b* by at least 0.5 in both Recall@1000 and Answer F1, one per paper, including an `F`-over-`SEC+H` counter-example. Retrieved chunk texts are not stored in run records, so the papers are re-chunked with the frozen parameters and checked against the stored chunk ids and lengths.

### D9. PDF parsing for the app and for RQ4

- **Spike (done, `docs/parser-spike.md`).** Five validation papers (latest arXiv PDFs) were parsed with GROBID 0.9.1 (`grobid/grobid:0.9.1-crf` in Docker; the deep-learning `-full` image was not tried because Docker Desktop has 8 GB of memory) and with Docling 2.154.0 on the GPU, and compared with the QASPER full text.
  - Docling kept more paragraphs intact (0.84 vs 0.75), found more headings (recall 0.81 vs 0.77), and had less noise (token share 0.18 vs 0.26).
  - GROBID was faster (1.6 vs about 5.5 s per paper) and finds titles natively.
- **Chosen parser: Docling** (`docling==2.154.0`). It needs no Docker server for the app, and it installs next to the pinned stack without conflicts. `torchvision` must come from the CUDA index (`0.29.1+cu130`); the PyPI wheel is CPU-only. The cost is a large dependency tree, a one-time model load per process (about 11 s), and slower parsing.
- **Adapter rules** (Docling to the D2 model, `source = "pdf-parser"`):
  - `section_header` items start sections; `text`, `paragraph` and `list_item` items become paragraphs; `caption` items become captions; page headers, page footers, footnotes, pictures, tables and formulas are dropped.
  - **Title**, in this order: the `title` item; the first `section_header` in reading order when it is not `Abstract`; the highest page-1 header above the `Abstract` heading (Docling moved the title block of a generated two-column PDF to the end of the reading order); the PDF metadata title; the first dropped front-matter line (1803.05160, whose title Docling labels as plain text).
  - **Front matter** is the part of page 1 above the first heading after the title, located by item position (reading order alone fails when the title block is moved). Items there are dropped unless they read as prose (at least 20 words, mostly lower-case, no e-mail address); prose is kept, so an abstract without a heading and body text placed early by reading-order errors survive. Without positions, everything before the first heading counts as front matter.
  - Later page-1 lines with an e-mail address (up to 30 words), or lines that repeat a dropped front-matter line, are dropped. Two-column reading order puts second author blocks inside the introduction (1503.00841, 1904.01548).
  - Everything from the `References` heading onward, including appendices, is dropped.
  - OCR is off; a PDF without extractable text is reported as an error (paper-parsing spec).
  - Parser output is cached by file hash under `cache/parsed/<parser>@<version>-items<format>/`; the adapter runs on the cached items.
- **Known limitation (recorded, not fixed).** Docling can label author names and text lines inside figures as `section_header`. In 1911.09241 (app case 1, `docs/case-studies/`) the names *Kentaro Inui* and *Akiko Aizawa* become sections, so the rest of the introduction after the second author block is filed under *Akiko Aizawa*, and the lines of Figure 1 become headings. The front-matter rule only drops items above the first heading after the title, and these names are not body paragraphs, so the paper-parsing spec is met, but section labels and `SEC`/`SEC+H` boundaries and prefixes can be wrong there. The adapter is left unchanged so the frozen RQ4 runs stay valid. The thesis lists this as a parser limitation; RQ4 already measures its total effect on retrieval.
- **Plain-text mode.** PyMuPDF text blocks in the PDF's own order, one unnamed section, an empty title, line-end hyphenation between lower-case letters joined. It stops at a block that is a references heading, so all RQ4 sources cover the same body text and differ only in structure (D3). This is the "no structure" condition of RQ4. Structure-aware strategies still run on it: with one unnamed section and an empty title, `SEC+H` merges consecutive text blocks up to the target with no prefix (block-aware merging without headings); RQ4 reports it alongside `F`.

### D10. RQ4 parser robustness (SHOULD, kept at the week-2 checkpoint on 2026-11-27, see `docs/decisions.md`)

- **Data.** A subset of 50-100 test papers. Download arXiv PDFs by QASPER id.
- **Structure sources compared:** QASPER full text (reference), the chosen parser, and plain text.
- **Strategies:** `F` and `SEC+H`, measured with Level 1 metrics only.
- **Evidence matching.** Gold evidence is matched to parsed text with the D5 metric unchanged. Before scoring, check whether each gold evidence paragraph can be found anywhere in the parsed document (`cov >= tau` against the whole document). Questions whose evidence cannot be found are reported, and recall is normalised by findable evidence.
- QASPER's full text comes from S2ORC, which was itself produced by PDF parsing. The thesis therefore calls it "curated parsed structure", not ground truth.
- **Implementation and results** (task group 9, 2026-11-27):
  - **Subset.** 100 test papers spread evenly over the sorted ids (`results/tables/rq4_subset.json`), the latest arXiv version of each; all 100 downloaded and parsed in both modes without errors.
  - **Locatability** uses the run's `tau` and `min_match` against all paragraphs of the evaluated document, and is fixed for the run, so threshold sensitivity recomputes recall over the same evidence. Questions with no locatable evidence are excluded as `unlocatable` and counted.
  - **Results** (dense, B = 1000, `results/tables/rq4_level1.md`): Recall@1000 `F` / `SEC+H` is 0.724 / 0.756 on QASPER text, 0.715 / 0.764 on Docling output, and 0.641 / 0.695 on plain text. Unlocatable evidence is 2.1%, 2.7% and 5.2% of entries. On the 1,020 evidence entries locatable in all three sources (294 questions), the ordering is the same. `SEC+H` keeps its advantage with parser structure, and both strategies lose about 6-8 points without structure.

### D11. Streamlit application

```
[Upload PDF] -> parse (D9, cached by file hash) -> chunk with winning strategy (default SEC+H, target 128)
            -> embed (bge, GPU) -> question box -> retrieve (B = 1000) -> DeepSeek answer
            -> answer with [n] citations -> expandable panels: section name + source paragraph text
```

- **Sidebar:** strategy selector (for demonstrations and the thesis case studies), budget, and a toggle to show retrieved chunks.
- **Validation:** functional tests of the core library plus 5 documented case demonstrations in `docs/case-studies/` (upload and parse errors, a cited factual answer, a list answer, `Unanswerable`, and `SEC+H` vs `F` retrieved chunks). The screenshots are taken by `experiments/capture_case_studies.py`, which runs the app and drives the installed Microsoft Edge with Playwright. No user study.
- **Integration check** (task 12.3, `experiments/app_e2e_check.py`). The app is driven in the browser, as for the case demonstrations, on 10 test questions chosen by a fixed rule (tasks 12.3). It checks that a cited chunk covers a gold evidence paragraph (D5 coverage >= 0.5). A citation can support a correct answer without being the annotated evidence: in the first sample the app answered correctly from the experimental-setup section while the gold evidence was in the abstract and introduction. So the pass rate measures agreement with QASPER's evidence annotation, not answer support. **Result** (2026-11-27, `docs/case-studies/`): 5 of 10 pass, mean Answer F1 0.548. Whenever the gold evidence was retrieved, the app cited it (coverage 0.96-0.99). Every failure is a retrieval miss, and for all 10 questions the app's outcome equals the question's Any-Hit@1000 in the RQ4 Docling run. Two failures are still answered correctly (F1 1.0) from passages the annotators did not mark. Ten questions is too few to estimate retrieval quality; over the whole RQ4 Docling run, `SEC+H` Any-Hit@1000 is 0.82.

### D12. Environment

- Python 3.11 in a virtual environment. PyTorch with CUDA for embeddings. Dependencies are pinned in `pyproject.toml`, including `matplotlib` for the thesis plots; `playwright` (dev extra) is only used for the case-study screenshots.
- Tests use `pytest` on small fixture documents: chunker invariants (no section crossing for `SEC`, provenance correctness, length caps), the coverage metric, and the budget packer.
- Tests that load the bge model are marked `model` (`pytest -m model`). Tests that need the QASPER download are marked `data` (`pytest -m data`). Both are skipped by default.

### D13. Four-week plan

| Week | Work |
|---|---|
| 1 | QASPER loader + document model, the 5 chunkers + tests, dense retrieval, the coverage metric, first Level 1 numbers on validation, parser spike (Docling chosen) |
| 2 | Tuning on validation, the DeepSeek generator + cache, the Answer F1 evaluator, Level 2 runs, BM25. **Checkpoint:** if the Level 1 and Level 2 test results are done, RQ4 stays in scope; otherwise it moves to future work. Both were done, and RQ4 was kept (2026-11-27). Start writing the methods and experimental-setup chapters. |
| 3 | Streamlit app, RQ4, significance tests, analysis tables and plots |
| 4 | Thesis writing, case demonstrations, buffer |

## Risks / Trade-offs

- [Verbose LLM answers deflate token F1, so scores would measure style rather than retrieval] → Strict output contract in the prompt (D6). Check answer lengths on validation, and report how often the model outputs Yes/No/Unanswerable.
- [The LLM may already know QASPER papers] → The no-context baseline measures this. Conclusions rest on differences between chunkers under the same generator.
- [Larger chunks look better under top-k] → The primary metric uses a fixed token budget (D4).
- [The coverage threshold `tau` is arbitrary] → Sensitivity analysis at 0.3, 0.5, and 0.8. Measured on test (dense, B = 1000): `SEC+H` / `SEC` / `P` lose at most 0.03 from tau = 0.3 to 0.8, while `F` falls from 0.799 to 0.537 and `SEM` from 0.762 to 0.535. Fixed and semantic chunks often cover only part of an evidence paragraph. At tau = 0.3 `F` ranks first at B = 1000 and 2000 (0.799 vs 0.793 for `SEC+H`), so the RQ1 claim is stated for tau >= 0.5 (`results/tables/threshold_sensitivity_test.md`).
- [Some gold evidence entries are section headings, which `SEC`/`SEC+H` content never contains] → Removed from Level 1 evidence and counted (D5).
- [`SEM` depends on hyperparameters and can look weak because of bad tuning] → Tune it on validation with the same effort as `SEC`. Done with 5 grid points: validation Recall@1000 rose from 0.557 (percentile 95) to 0.607 (percentile 70).
- [The model abstains too often (`Unanswerable` although the evidence is in the context), which lowers F1 for every strategy] → The `No` rule in the prompt (D6, version 2). Check per-type F1 and the share of `Unanswerable` answers on the validation run before freezing the prompt.
- [DeepSeek rate limits, outages, or model updates] → Resumable cached runs. Record the model name and run date in the config. Freeze the cache after the test runs. `deepseek-chat` is an alias: on 2026-11-27 it answered as `deepseek-flash`, so the model name returned by the API is stored with every response.
- [The PDF parser loses structure: reading-order errors in two-column layouts, front matter, figure text] → Docling chosen for its paragraph and heading quality (D9). Position-based adapter rules handle the title, front matter, and author blocks moved by reading order, and RQ4 normalises recall by locatable evidence (D10). Author names and figure text parsed as headings remain a recorded limitation (D9).
- [In RQ4, arXiv PDF versions can differ from QASPER text] → Findable-evidence normalisation, with excluded counts reported (D10) (measured: 2.7% of evidence unlocatable for Docling, 5.2% for plain text).
- [The four-week schedule may slip] → The week-2 checkpoint drops RQ4 first, then BM25. MUST items are protected.
- [Within-paper retrieval does not show corpus-scale behaviour] → Stated as a limitation and listed as future work.

## Open Questions

- Resolved: the final values for the `SEC` target size, the `F` window, and the `SEM` percentile come from validation tuning (D3, tuned values).
- The exact DeepSeek model version available at run time. It is recorded in run configs.
