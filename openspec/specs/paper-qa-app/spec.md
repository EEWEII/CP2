# paper-qa-app Specification

## Purpose

An English web interface where students, teachers, and researchers upload one research paper as a PDF, ask questions about it, and get concise answers with citations they can inspect in the paper's own sections and paragraphs.

## Requirements

### Requirement: Single-paper upload and processing
The application SHALL let the user upload one PDF. It SHALL parse, chunk, and index the paper with the default strategy and show progress while processing. Uploading a new PDF SHALL replace the current paper and clear its question history.

#### Scenario: Successful upload
- **WHEN** a user uploads a valid paper PDF
- **THEN** the application shows a processing indicator and then the paper title, the number of detected sections, and a ready-to-ask state

#### Scenario: Replacing the paper
- **WHEN** a user uploads a second PDF after asking questions about the first
- **THEN** the application answers only from the second paper and the earlier question history is cleared

### Requirement: Parsing errors shown to the user
The application SHALL show a readable error message, and SHALL NOT crash, when an uploaded file cannot be parsed.

#### Scenario: Unparseable upload
- **WHEN** a user uploads a file that cannot be parsed
- **THEN** the application shows a message that the paper could not be read and stays usable for another upload

### Requirement: Question answering with citations
The application SHALL answer a typed question about the uploaded paper with a concise answer containing citation markers. Each marker SHALL be shown with the section name of its source.

#### Scenario: Asking a question
- **WHEN** a user asks "Which datasets are used for evaluation?" about an uploaded paper
- **THEN** the application shows an answer with at least one citation marker labelled with a section name, or `Unanswerable` if the paper does not contain the information

### Requirement: Inspectable evidence
The application SHALL let the user expand each citation to see the full source text of the cited chunk, with its section name.

#### Scenario: Expanding a citation
- **WHEN** a user expands citation [1] under an answer
- **THEN** the section name and full text of the first context chunk are displayed

### Requirement: Strategy and budget controls
The application SHALL let the user choose the chunking strategy (`F`, `SEM`, `P`, `SEC`, `SEC+H`) and the retrieval token budget, defaulting to the evaluated best configuration. Changing the strategy SHALL rebuild the index for the current paper. The user SHALL be able to show all retrieved chunks for an answer.

#### Scenario: Switching strategy
- **WHEN** a user switches the strategy from `SEC+H` to `F`
- **THEN** the paper is re-chunked and re-indexed with `F`, and later answers use `F` chunks

#### Scenario: Showing retrieved chunks
- **WHEN** a user enables the option to show retrieved chunks
- **THEN** each answer lists every retrieved chunk in rank order with its score and section name

### Requirement: Session question history
The application SHALL keep the questions and answers asked about the current paper during the session and display them in order.

#### Scenario: Multiple questions
- **WHEN** a user asks two questions in a row
- **THEN** both questions and their answers are shown in the order they were asked

### Requirement: Missing configuration reported
The application SHALL tell the user when the LLM API key is not configured, and SHALL NOT accept questions until it is.

#### Scenario: No API key
- **WHEN** the application starts without an LLM API key configured
- **THEN** it shows a message explaining that the key must be set, and the question input is disabled
