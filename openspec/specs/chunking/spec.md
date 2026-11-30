# chunking Specification

## Purpose

Splits a structured document into retrievable chunks using a named strategy. Every chunk records where its text came from, so strategies can be compared fairly and answers can cite their sources.

## Requirements

### Requirement: Named, configurable chunking strategies
The system SHALL provide chunking strategies identified by `F`, `SEM`, `P`, `SEC`, and `SEC+H`. Each strategy SHALL accept its parameters from configuration. Given the same document and parameters, it SHALL produce identical chunks every time.

#### Scenario: Selecting a strategy by identifier
- **WHEN** chunking is requested with strategy `SEC` and a target length of 256 tokens
- **THEN** the system produces chunks using the `SEC` rules with that target length

#### Scenario: Unknown strategy
- **WHEN** chunking is requested with an identifier that is not a known strategy
- **THEN** the system returns an error listing the valid strategy identifiers

#### Scenario: Deterministic output
- **WHEN** the same document is chunked twice with the same strategy and parameters
- **THEN** both runs produce identical chunk texts in identical order

### Requirement: Chunk provenance
Every chunk SHALL record its strategy, its document identifier, and its provenance: the list of (section index, paragraph index, character start, character end) spans its content came from. Concatenating the provenance spans SHALL reproduce the chunk's content text.

#### Scenario: Provenance reproduces content
- **WHEN** any chunk is produced by any strategy from a structured document
- **THEN** concatenating the source text at its provenance spans yields the chunk's content text, ignoring whitespace used to join paragraphs

### Requirement: Single length measure
All chunk lengths and caps SHALL be measured in tokens of the retrieval embedding model's tokenizer. No chunk's embedded text, together with the model's special tokens, SHALL exceed the embedding model's maximum input length.

#### Scenario: Long paragraph is capped
- **WHEN** a document contains a paragraph longer than the maximum chunk length
- **THEN** that paragraph is split at sentence boundaries into chunks that each fit within the maximum length

### Requirement: Fixed-size baseline (F)
Strategy `F` SHALL split the document's linearised text into windows of a configured token length with a configured overlap. The linearised text contains section headings as plain lines followed by their paragraphs. `F` SHALL ignore section and paragraph boundaries when splitting.

#### Scenario: Windows with overlap
- **WHEN** a linearised text of 1,000 tokens is chunked with `F` at 256 tokens and an overlap of 50
- **THEN** consecutive chunks share 50 tokens, every chunk except possibly the last has exactly 256 tokens, and every token of the text is in at least one chunk

### Requirement: Semantic baseline (SEM)
Strategy `SEM` SHALL split the linearised text into sentences and start a new chunk where the semantic distance between adjacent sentences exceeds a configured percentile threshold. It SHALL also start a new chunk when the maximum length would be exceeded. Section boundaries SHALL NOT be used.

#### Scenario: Topic shift creates a boundary
- **WHEN** the distance between two adjacent sentences is above the configured percentile threshold
- **THEN** a chunk boundary is placed between those two sentences

### Requirement: Paragraph strategy (P)
Strategy `P` SHALL produce one chunk per paragraph. A paragraph longer than the maximum length is split at sentence boundaries.

#### Scenario: One chunk per paragraph
- **WHEN** a document with 12 paragraphs, all shorter than the maximum length, is chunked with `P`
- **THEN** exactly 12 chunks are produced, each containing exactly one paragraph

### Requirement: Section-bounded merging (SEC)
Strategy `SEC` SHALL merge consecutive whole paragraphs within the same section until adding the next paragraph would exceed the target length. A chunk SHALL never contain text from more than one section. A paragraph SHALL only be split when it alone exceeds the maximum length, which for `SEC` is reduced by the length of the section's `SEC+H` heading prefix.

#### Scenario: Room reserved for the heading prefix
- **WHEN** a paragraph fits the maximum length on its own but not together with its section's `SEC+H` prefix
- **THEN** `SEC` and `SEC+H` both split it at the same sentence boundaries

#### Scenario: Short paragraphs merged within a section
- **WHEN** a section contains four paragraphs of 80 tokens each and the target length is 256
- **THEN** `SEC` produces one chunk with the first three paragraphs and one chunk with the fourth

#### Scenario: No section crossing
- **WHEN** a section ends with a 50-token paragraph and the next section begins with a 50-token paragraph
- **THEN** the two paragraphs are placed in different chunks

### Requirement: Heading-context variant (SEC+H)
Strategy `SEC+H` SHALL produce the same content chunks as `SEC` with the same parameters, and SHALL prefix each chunk's embedded and displayed text with `"<title> > <section name>"`. A nested section name such as `Method ::: Encoder` is written as `Method > Encoder`. The prefix SHALL NOT be counted as paper content for evidence coverage.

#### Scenario: Same boundaries as SEC
- **WHEN** a document is chunked with `SEC` and with `SEC+H` using the same parameters
- **THEN** both produce the same number of chunks with identical provenance spans

#### Scenario: Prefix added to text
- **WHEN** a `SEC+H` chunk comes from section "Experiments" of a paper titled "X"
- **THEN** its embedded text begins with "X > Experiments"
