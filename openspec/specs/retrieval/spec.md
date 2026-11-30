# retrieval Specification

## Purpose

Indexes the chunks of a single paper and returns the chunks most relevant to a question. Results are limited either by a token budget or by a chunk count, so chunking strategies can be compared on equal terms.

## Requirements

### Requirement: Per-document index
The system SHALL build a retrieval index over the chunks of one document. Retrieval for a question SHALL only return chunks from that document.

#### Scenario: Retrieval scoped to one paper
- **WHEN** a question is asked against the index of paper A
- **THEN** every returned chunk has paper A's document identifier

### Requirement: Dense and lexical retrieval methods
The system SHALL support a dense method (semantic embedding similarity) and a lexical method (BM25 term matching), selectable by configuration. Both SHALL return chunks ranked by descending relevance score.

#### Scenario: Selecting the lexical method
- **WHEN** retrieval is configured with the lexical method
- **THEN** chunks are ranked by lexical relevance and each result includes its score

#### Scenario: Ranked output
- **WHEN** any method returns results
- **THEN** results are ordered from highest to lowest score and ties are broken by document order

### Requirement: Token-budget packing
The system SHALL support a token budget B. It SHALL take ranked chunks in order until their content length reaches B, truncating the last chunk so the total content length equals B. If all chunks fit, it SHALL stop with less than B.

#### Scenario: Budget reached exactly
- **WHEN** retrieval with B = 1000 ranks chunks of 400, 400, and 400 content tokens first
- **THEN** the result contains the first two chunks in full and the first 200 tokens of the third, for 1000 tokens in total

#### Scenario: Document smaller than budget
- **WHEN** a document's chunks total 600 tokens and B = 1000
- **THEN** all chunks are returned and the total is 600 tokens

### Requirement: Top-k retrieval
The system SHALL also support returning the top k ranked chunks without truncation.

#### Scenario: Top-3 retrieval
- **WHEN** retrieval is requested with k = 3 on a document with 20 chunks
- **THEN** exactly the three highest-scoring chunks are returned untruncated

### Requirement: Embedding reuse
The system SHALL cache chunk embeddings, keyed by strategy, strategy parameters, and document. Unchanged chunks SHALL NOT be embedded again in later runs. A cached entry SHALL only be reused when the chunk texts it was computed from are unchanged.

#### Scenario: Second run reuses embeddings
- **WHEN** an experiment is rerun with the same strategy, parameters, and documents
- **THEN** no chunk embeddings are recomputed

#### Scenario: Changed parameters invalidate the cache
- **WHEN** the strategy parameters change
- **THEN** embeddings are recomputed for the new chunks

#### Scenario: Changed chunk texts invalidate the cache
- **WHEN** the chunk texts of a document change while the strategy, parameters, and document are unchanged
- **THEN** embeddings are recomputed for the new chunks
