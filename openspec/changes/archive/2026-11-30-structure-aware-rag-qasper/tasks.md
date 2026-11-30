# Tasks

Priority tags follow proposal.md: [MUST], [SHOULD], [COULD]. Week numbers follow design.md D13.

## 1. Project setup (week 1) [MUST]

- [x] 1.1 Create the repository layout (`src/sarag/`, `experiments/configs/`, `app/`, `tests/`, `results/`, `cache/`), `pyproject.toml` with pinned dependencies, and `.gitignore` covering `results/` raw outputs, `cache/`, and `.env`. Verify with `pip install -e .` succeeding in a fresh Python 3.11 venv.
- [x] 1.2 Install PyTorch with CUDA and check GPU access. Verify with a one-line check that prints `True` for CUDA availability and the RTX 4070 device name.
- [x] 1.3 Add a config loader for YAML experiment configs, plus a run-directory helper that saves the resolved config. Verify with a unit test that loads a sample config and writes `config.yaml` into a new run directory.

## 2. Document model and QASPER loading (week 1) [MUST]

- [x] 2.1 Implement the structured document model (document, section, paragraph, captions, source label) from design D2. Verify with unit tests covering ordering and the index fields.
- [x] 2.2 Implement the QASPER loader for the train/validation/test splits, converting records into documents: abstract as section 0, empty paragraphs skipped, captions kept separately. Verify with tests on a small fixture record, and by checking that the validation split loads 281 papers and 1,005 questions.
- [x] 2.3 Implement QASPER question/answer access: answer type per annotator, textual evidence vs `FLOAT SELECTED` evidence, unanswerable flags. Verify with tests on fixture questions of all four answer types.
- [x] 2.4 Write `docs/data.md` describing the document model and the QASPER field mapping. Verify that it matches the loader's behaviour on the fixture.

## 3. Chunking strategies (week 1) [MUST]

- [x] 3.1 Implement the shared tokenizer-length utility (embedding model tokenizer), sentence splitting, and chunk provenance spans. Verify with tests showing that provenance spans reproduce the chunk text.
- [x] 3.2 Implement the strategy registry with unknown-strategy errors and deterministic output. Verify with tests for an unknown identifier and for repeated identical runs.
- [x] 3.3 Implement `F` (fixed-size windows with overlap over the linearised text). Verify with tests for window length, overlap, and full token coverage.
- [x] 3.4 Implement `P` (one chunk per paragraph, long paragraphs split at sentences). Verify with tests for chunk count and the length cap.
- [x] 3.5 Implement `SEC` (merge within a section up to the target length, never crossing sections). Verify with tests for the 4x80-token merge case and the no-section-crossing case from the chunking spec.
- [x] 3.6 Implement `SEC+H` (same boundaries as `SEC`, plus a "title > section" prefix on embedded/displayed text only). Verify with tests for identical provenance to `SEC` and for the prefix format.
- [x] 3.7 Implement `SEM` (sentence embeddings, percentile breakpoint, length cap, no use of section boundaries). Verify with a test showing that a planted topic shift produces a boundary, and that no chunk exceeds the cap.
- [x] 3.8 Add a chunk-statistics script (chunk count, mean/max length per strategy) over the validation split. Verify that it runs and that no chunk's model input (embedded text plus special tokens) exceeds 512 tokens for any strategy.

## 4. Retrieval (week 1) [MUST, BM25 SHOULD]

- [x] 4.1 Implement dense retrieval with the bge embedding model, the query instruction prefix, per-document cosine ranking, and deterministic tie-breaking. Verify with a test where a question that is lexically identical to a paragraph ranks that paragraph first.
- [x] 4.2 Implement the on-disk embedding cache keyed by (strategy, params hash, document). Verify with a test showing that a second run computes no new embeddings, and that changed params trigger re-embedding.
- [x] 4.3 Implement token-budget packing (truncating the last chunk) and top-k retrieval. Verify with tests for the 400/400/400 at B = 1000 case and for a document smaller than the budget.
- [x] 4.4 [SHOULD] Implement BM25 retrieval behind the same interface. Verify with a test that it returns ranked, scored results from a single document only.

## 5. Retrieval evaluation (week 1) [MUST]

- [x] 5.1 Implement the evidence coverage metric (normalisation, in-order token matching, union across chunks, prefix excluded). Verify with tests for the verbatim, split-across-chunks (0.4 + 0.3 = 0.7), and prefix-only scenarios.
- [x] 5.2 Implement Evidence Recall@B, Any-Hit@B, and MRR with the maximum over annotators, plus section-heading evidence removal, the exclusion rules (unanswerable, no-evidence, figure/table-only, heading-only), and their counts. Verify with tests for the multi-annotator, unanswerable-exclusion, heading-evidence-removal, and heading-only-exclusion scenarios.
- [x] 5.3 Implement the Level 1 run script, writing `per_question.jsonl` and `summary.json`. Verify by running `F` and `SEC+H` with dense retrieval at B = 1000 on the validation split and checking the run directory contents.
- [x] 5.4 Implement threshold sensitivity recomputed from saved records. Verify that recomputing a completed run at tau = 0.8 needs no retriever calls.
- [x] 5.5 Run the parser spike (design D9): parse 5 QASPER papers with GROBID and Docling, and record the comparison and the chosen parser in `docs/parser-spike.md`. Verify that the document exists and names the chosen parser.

## 6. Answer generation (week 2) [MUST]

- [x] 6.1 Implement the DeepSeek client with the API key from the environment or `.env`, a missing-key error, temperature 0, and retries with increasing delays for rate limits and server errors. Verify with tests using a mocked API (missing key, rate limit followed by success).
- [x] 6.2 Implement the SQLite request/response cache keyed by model, messages, and params, with no API key stored. Verify with a test showing that a repeated request makes no API call, and by inspecting a cached record for absence of the key.
- [x] 6.3 Implement the prompt builder (numbered context blocks with section names, the answer format contract) and the no-context and oracle modes. Verify with snapshot tests of the rendered prompts for each mode.
- [x] 6.4 Implement citation parsing: map `[n]` to chunk provenance, drop invalid markers, produce clean answer text. Verify with tests for "BERT and ELMo [1][3]" and the out-of-range [7] case.
- [x] 6.5 Do a smoke test on 20 validation questions with `SEC+H`. Verify by manually checking that yes/no answers are exactly `Yes`/`No`, `Unanswerable` appears where expected, and answers are short. Record the answer-length statistics.

## 7. End-to-end evaluation (week 2) [MUST]

- [x] 7.1 Vendor or port the official QASPER answer-F1 logic, with attribution. Verify with tests showing that it matches the official evaluator's output on a fixture prediction file.
- [x] 7.2 Implement the answer-type breakdown (type taken from the best-matching annotator) and per-type counts. Verify with tests on fixture questions covering all four types.
- [x] 7.3 Implement the Level 2 run script (resumable via the cache) and reuse the Level 1 split guard, which refuses tuning runs on test. Verify by running 50 validation questions, interrupting, restarting, and confirming no duplicate API calls. Also verify that a tuning config on test is rejected. Use this run to check the prompt (design D6): report per-type F1 and the share of `Unanswerable` answers, and freeze the prompt version before any test run.
- [x] 7.4 Implement the paired bootstrap comparison (default 1,000 resamples, 95% CI). Verify with a test showing that identical runs give a difference of 0 and a CI containing 0.

## 8. Experiments (week 2) [MUST, marked items SHOULD]

- [x] 8.1 Tune on validation with Level 1 Evidence Recall@1000: the `F` size/overlap grid, the `SEM` percentile grid, and the `SEC` target grid. Freeze the chosen values in `experiments/configs/final/`. Verify that a tuning summary table exists and that the final configs reference only the chosen values.
- [x] 8.2 Run the Level 1 test matrix: 5 strategies x dense x B in {500, 1000, 2000}, with top-k cuts in {1, 3, 5} reported from the same runs. Verify that 15 completed run directories exist with summaries.
- [x] 8.3 [SHOULD] Run the Level 1 test matrix with BM25. Verify that 15 more completed run directories exist.
- [x] 8.4 Run Level 2 on test: 5 strategies x dense x B = 1000, plus no-context and oracle. Verify that 7 completed run directories exist with overall and per-type F1.
- [x] 8.5 **Week-2 checkpoint.** Decide whether RQ4 stays in scope, and record the decision and its reason in `docs/decisions.md`. Verify that the document has the decision.

## 9. Parser robustness, RQ4 (week 3) [SHOULD, kept at 8.5]

- [x] 9.1 Implement the PDF parsing adapter for Docling (the parser chosen in 5.5) into the document model, following the D9 adapter rules: references excluded, front matter dropped, errors for non-PDF and no-text files, cache by content hash. Add `docling` to `pyproject.toml` and the CUDA `torchvision` to the README setup. Also implement the plain-text fallback. Verify with tests on 2 sample PDFs, on an invalid file, and on a PDF whose author and affiliation lines must not appear as body paragraphs.
- [x] 9.2 Download arXiv PDFs for a 50-100 paper test subset and record any download failures. Verify with a manifest listing the downloaded and failed ids.
- [x] 9.3 Implement the locatable-evidence check and recall normalised by locatable evidence, with unlocatable counts. Verify with a test where evidence missing from the parsed text is excluded and counted.
- [x] 9.4 Run Level 1 for {QASPER, parser, plain text} x {`F`, `SEC+H`} on the subset. Verify that 6 completed run directories exist and that unlocatable-evidence rates are reported.

Note: RQ4 was kept at 8.5, so task 9.1 is done in group 9; task 10.1 only checks that the adapter exists.

Note: group 9 results are in `results/tables/rq4_level1.md` (from `experiments/rq4_table.py`); 11.1 includes that table. The D5 edge cases (heading names ending in `:` and evidence shorter than `min_match`) are recorded as a thesis limitation, not fixed (design D5).

## 10. Streamlit application (week 3) [MUST]

- [x] 10.1 Ensure the PDF parsing adapter from 9.1 exists (implement it here if RQ4 was dropped). Verify with the same tests as 9.1.
- [x] 10.2 Build upload and processing: progress indicator; title and section count shown; a new upload replaces the paper and clears history; readable parse errors. Verify by manual check with a valid PDF, a second PDF, and an invalid file.
- [x] 10.3 Build question answering with citations labelled by section, expandable evidence, and session history. Verify by manual check on 3 questions about a sample paper.
- [x] 10.4 Add the sidebar controls: strategy selector (re-index on change), budget, show-retrieved-chunks toggle with scores; defaults set to the best evaluated configuration (`SEC+H`, target 128, B = 1000, as in `experiments/configs/final/`). Verify by manual check that switching to `F` changes the retrieved chunks.
- [x] 10.5 Handle a missing API key: show a message and disable the question input. Verify by starting the app without the key.
- [x] 10.6 Write `docs/app.md` with run instructions (`streamlit run app/streamlit_app.py`, key setup). Verify by following the instructions from a clean shell.

## 11. Analysis and thesis material (weeks 3-4) [MUST, marked items SHOULD]

- [x] 11.1 Implement `analyze.py` to build the result tables (Level 1, Level 2, per-type, threshold sensitivity, RQ4 if run) and plots from run directories only, listing the source run ids. Verify that rerunning reproduces identical tables.
- [x] 11.2 Run paired bootstrap tests for the key pairs (`SEC+H` vs `F`, `SEC` vs `P`, `SEC+H` vs `SEC`, `SEC+H` vs `SEM`) on the Level 1 and Level 2 metrics. Verify that a significance table with mean differences and 95% CIs exists.
- [x] 11.3 [SHOULD] Analyse the per-answer-type breakdown and select 3-5 qualitative examples where strategies differ. Verify that the examples are saved with question, retrieved chunks, and answers per strategy.
- [x] 11.4 Prepare 3-5 application case demonstrations (screenshots plus a short description each). Verify that they are stored under `docs/case-studies/`.

Note: group 11 outputs are in `results/tables/` (`level1_test`, `level2_test`, `answer_types_test`, `threshold_sensitivity_test`, `significance_test`, `qualitative_examples`, `rq4_level1`), `results/figures/`, and `docs/case-studies/`. The Docling author-name headings found in case 1 are recorded as a limitation, not fixed (design D9).

## 12. Integration checks (week 4)

- [x] 12.1 Run the full test suite. Verify that `pytest` passes with no failures.
- [x] 12.2 Do a reproducibility check: rerun one Level 1 and one Level 2 test configuration from scratch using the cache. Verify that the summaries match the original runs exactly.
- [x] 12.3 Do an end-to-end app check (`experiments/app_e2e_check.py`) on 10 QASPER test questions chosen by a fixed rule: the RQ4 subset papers in sorted id order (without 1911.09241, used by the case demonstrations), and from each paper the first question whose annotators all answered extractively and whose usable evidence (D5) is all locatable in the app's Docling parse; the first 10 papers with such a question give one question each. Upload each PDF to the app with its defaults, ask the question, and count a pass when a cited chunk covers a gold evidence paragraph at coverage >= 0.5 (D5, `min_match` 3). Verify that `docs/case-studies/` records all 10 results with the pass rate, and for each failure whether the gold evidence was retrieved at all, whether the answer is still correct, and how the same question scored in the RQ4 Level 1 Docling run.

Note: 12.2 reran `l1-test-SEC+H-dense-B1000` and `l2-test-SEC+H-dense-B1000` into `results/repro/` (git-ignored; `analyze.py` only reads the top level of `results/`, so the thesis tables keep their source runs). Every metric field of both summaries is identical to the original run. Only run bookkeeping differs: `run_id`, `seconds`, the embedding and LLM cache counters, and `api_calls` (0 in the rerun). The Level 1 `per_question.jsonl` is byte-identical. The Level 2 records differ only in `cached`/`api_calls`, plus the `usage` metadata of one of two identically worded questions in one paper, which share one cached response; the answers are identical. The first 12.3 sample (1603.07252, *What domain of text are they working with?*) failed: the answer `News` is correct (F1 1.0) and its citation supports it, but no retrieved chunk covers the gold evidence, which matches its Level 1 recall of 0 in every source. One question was therefore extended to 10.

## 13. Optional extensions [COULD]

Note: both COULD items were moved to future work on 2026-11-30, so that the remaining time goes to the thesis (proposal, Priorities):
- 13.1 `HIER` (retrieve with `P`, expand to the `SEC` parent within the budget). `SEC` and `P` barely differ on test (design D7), so a small-to-big variant is unlikely to change the conclusions.
- 13.2 LLM-as-judge for abstractive answers. Answer F1 stays the only answer metric; its blind spot for paraphrases and abbreviations is a thesis limitation (design D7).

## Workflow follow-up

- Archive the change after implementation and review are complete.
- Verify the archived specs under `openspec/specs/`.
