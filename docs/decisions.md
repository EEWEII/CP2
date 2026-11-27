# Decisions

Scope and plan decisions taken during implementation, with the reason for each. Design-level choices are in `openspec/changes/structure-aware-rag-qasper/design.md`; this file records checkpoint decisions.

## Week-2 checkpoint: RQ4 stays in scope (task 8.5, 2026-11-27)

**Decision: keep RQ4** (parser robustness, design D10). Task group 9 is the next experiment work.

**Rule applied.** Design D13 says RQ4 stays in scope if the Level 1 and Level 2 test results are done by the end of week 2. Both are done:

- Validation tuning (task 8.1): 25 Level 1 grid points; the chosen values are frozen in `experiments/configs/final/` (`results/tables/tuning_validation.md`).
- Level 1 test matrix: 15 dense runs (task 8.2) and 15 BM25 runs (task 8.3).
- Level 2 test runs (task 8.4): the 5 strategies with dense retrieval at B = 1000, plus no-context and oracle, on all 1,451 test questions with no failed calls.

**Reasons.**

- **Schedule.** The checkpoint was reached on 2026-11-27, with about four weeks left before the deadline (around 2026-12-26).
- **Small added cost.** The Docling adapter (task 9.1) is required for the application anyway (tasks 9.1 and 10.1). RQ4 only adds the PDF download for a 50-100 paper test subset (9.2), the locatable-evidence check (9.3), and 6 Level 1 runs (9.4). These need no LLM calls, so they add no API cost, and the estimate is 1-2 days.
- **Thesis value.** The test results favour `SEC+H` (Recall@1000 0.774 vs 0.712 for `F`; Answer F1 0.561 vs 0.540). RQ4 tests whether that advantage holds when structure comes from a real PDF parser, which is how the application gets it.

**Fallback.** If group 9 runs over schedule, MUST items keep priority (design D13 risks): the application (group 10) and the analysis (group 11) come first. RQ4 would then be reported on a smaller subset, or as future work.
