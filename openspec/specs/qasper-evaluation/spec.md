# qasper-evaluation Specification

## Purpose

Runs configured chunking/retrieval/generation experiments on QASPER splits. It reports evidence-retrieval metrics and answer F1, including breakdowns, reference baselines, significance tests, and parser-robustness comparisons, in a reproducible way.

## Requirements

### Requirement: Config-driven experiment runs
The system SHALL run experiments from a configuration file that specifies the split, the strategy and its parameters, the retrieval method, the budget or k, and the generation mode. Each run SHALL save its full configuration, per-question records, and a summary under a unique run directory.

#### Scenario: Run outputs saved
- **WHEN** an experiment run completes
- **THEN** its run directory contains the resolved configuration, one record per evaluated question, and a summary of aggregate metrics

### Requirement: Split discipline
Experiments SHALL run on the train, validation, or test split as configured. Parameter-tuning runs SHALL be restricted to the validation split.

#### Scenario: Tuning on test is refused
- **WHEN** a run marked as a tuning run is configured with the test split
- **THEN** the system refuses to start and reports that tuning is only allowed on validation

### Requirement: Evidence coverage metric
For each gold textual evidence paragraph, the system SHALL compute coverage: the fraction of its normalised tokens that are matched in order within the retrieved content text. A paragraph SHALL count as retrieved when coverage meets a configured threshold (default 0.5). Heading prefixes SHALL be excluded. Only in-order matches of at least a configured number of consecutive tokens (default 3) SHALL count.

#### Scenario: Evidence fully inside one chunk
- **WHEN** a gold evidence paragraph appears verbatim within a retrieved chunk
- **THEN** its coverage is 1.0 and it counts as retrieved

#### Scenario: Evidence split across chunks
- **WHEN** 40% of an evidence paragraph is in one retrieved chunk and another 30% is in a second retrieved chunk
- **THEN** its coverage is 0.7

#### Scenario: Prefix does not count
- **WHEN** an evidence paragraph's text matches only a chunk's heading prefix
- **THEN** that match contributes nothing to coverage

#### Scenario: Scattered common words do not count
- **WHEN** a retrieved chunk shares only isolated common words such as "the" and "of" with an evidence paragraph, and no run of 3 consecutive matching tokens
- **THEN** that chunk adds nothing to the paragraph's coverage

### Requirement: Retrieval metrics
The system SHALL report Evidence Recall@B, Any-Hit@B, and MRR for each question. Each metric SHALL be computed per annotator, and the maximum across annotators SHALL be used. Metrics SHALL also be computed for top-k retrieval. Annotators who marked the question unanswerable or have no usable textual evidence SHALL be left out of the maximum.

#### Scenario: Multiple annotators
- **WHEN** a question has two annotators whose evidence recalls are 0.5 and 1.0
- **THEN** the reported Evidence Recall for that question is 1.0

#### Scenario: Annotator without evidence ignored
- **WHEN** one annotator marked a question unanswerable and another gave textual evidence with a recall of 0.5
- **THEN** the reported Evidence Recall for that question is 0.5

### Requirement: Heading evidence removal
Retrieval metrics SHALL NOT use gold evidence entries that are section headings. An entry is a heading when, after trimming whitespace and a trailing colon, it equals a section name of the paper or the last `:::` part of one. The number of removed heading entries SHALL be reported.

#### Scenario: Section-heading evidence removed
- **WHEN** an annotator's evidence contains the entry "Experiments ::: Results" and the paper has a section with that name
- **THEN** that entry is not used for retrieval metrics and is counted as removed heading evidence

### Requirement: Retrieval evaluation exclusions
Retrieval metrics SHALL exclude questions that every annotator marked unanswerable, questions whose answering annotators gave no evidence at all, questions whose evidence is only figure/table evidence, and questions whose remaining evidence is only section headings. The number of excluded questions SHALL be reported for each reason.

#### Scenario: Unanswerable question excluded
- **WHEN** every annotator of a question marked it unanswerable
- **THEN** the question is left out of retrieval metrics and counted under the unanswerable exclusion

#### Scenario: Heading-only question excluded
- **WHEN** every evidence entry of an answerable question is a section heading or figure/table evidence, and at least one is a heading
- **THEN** the question is left out of retrieval metrics and counted under the heading-only exclusion

#### Scenario: Question without evidence excluded
- **WHEN** every annotator who answered a question gave no evidence entries
- **THEN** the question is left out of retrieval metrics and counted under the no-evidence exclusion

### Requirement: Answer F1 compatible with the official QASPER evaluation
The system SHALL compute answer F1 using the official QASPER normalisation and token-F1 definitions, taking the maximum over annotators. Yes/no answers are compared as `Yes`/`No` and unanswerable answers as `Unanswerable`.

#### Scenario: Exact yes/no match
- **WHEN** the prediction is `Yes` and an annotator's answer is yes
- **THEN** that annotator's F1 is 1.0

#### Scenario: Unanswerable match
- **WHEN** the prediction is `Unanswerable` and an annotator marked the question unanswerable
- **THEN** that annotator's F1 is 1.0

### Requirement: Breakdown by answer type
The system SHALL report answer F1 overall and separately for extractive, abstractive, yes/no, and unanswerable questions. The type is taken from the gold annotation that gives the highest F1.

#### Scenario: Per-type table
- **WHEN** an end-to-end run completes
- **THEN** the summary contains overall F1 and F1 for each of the four answer types, each with its question count

### Requirement: Reference baselines
The system SHALL support end-to-end runs in no-context mode and oracle-evidence mode on the same questions as the chunking runs, and SHALL report them alongside the chunking results.

#### Scenario: Oracle uses gold evidence
- **WHEN** an oracle run is executed
- **THEN** each question's context is its gold textual evidence paragraphs, and no retrieval is performed

### Requirement: Paired significance testing
The system SHALL compare two runs over the same questions using a paired bootstrap with a configurable number of resamples (default 1,000). It SHALL report the mean difference and a 95% confidence interval.

#### Scenario: Comparing two strategies
- **WHEN** a `SEC+H` run and an `F` run on the same test questions are compared
- **THEN** the system reports the mean metric difference and its 95% confidence interval

### Requirement: Threshold sensitivity
The system SHALL recompute retrieval metrics at other coverage thresholds (default 0.3, 0.5, 0.8) from saved run records, without running retrieval again.

#### Scenario: Recompute at another threshold
- **WHEN** a sensitivity analysis at threshold 0.8 is requested for a completed run
- **THEN** metrics at 0.8 are produced from the saved records without calling the retriever

### Requirement: Parser-robustness evaluation
The system SHALL evaluate retrieval on documents built from parsed PDFs or plain text for a chosen subset of papers. It SHALL first find which gold evidence paragraphs can be located in each parsed document, and normalise recall by those. Unlocatable evidence SHALL be counted and reported.

#### Scenario: Evidence missing from the parsed PDF
- **WHEN** a gold evidence paragraph cannot be located in a paper's parsed document at the coverage threshold
- **THEN** that paragraph is excluded from the recall denominator and counted as unlocatable

#### Scenario: Question without locatable evidence
- **WHEN** none of a question's usable evidence can be located in the parsed document
- **THEN** the question is excluded from retrieval metrics, counted under its own exclusion reason, and the run reports its unlocatable-evidence rate

### Requirement: Result tables and plots
The system SHALL generate the thesis tables and figures only from saved run records, so every reported number can be traced to a run directory.

#### Scenario: Regenerating tables
- **WHEN** the analysis step runs over a set of run directories
- **THEN** it produces result tables and plots and lists the run directories used for each
