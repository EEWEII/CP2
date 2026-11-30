# answer-generation Specification

## Purpose

Produces concise, QASPER-compatible answers from retrieved chunks using a large language model, with citations back to the source chunks. LLM calls are cached so experiments can be reproduced and stay cheap.

## Requirements

### Requirement: Grounded answers from numbered context
The system SHALL give the language model the question and the retrieved chunks as numbered context blocks. Each block SHALL be labelled with its section name. The model SHALL be instructed to answer only from that context.

#### Scenario: Context blocks presented in rank order
- **WHEN** an answer is generated from three retrieved chunks
- **THEN** the model receives blocks numbered [1], [2], [3] in rank order, each showing its section name and chunk text

### Requirement: Answer format contract
The system SHALL instruct the model to answer yes/no questions with exactly `Yes` or `No`, answering `No` when the context shows that the paper does not do or contain what is asked. It SHALL instruct the model to answer exactly `Unanswerable` only when the context does not answer the question at all, and otherwise to give the shortest sufficient answer, preferably copied from the context.

#### Scenario: Yes/no question
- **WHEN** the question is "Do they evaluate on English data?" and the context supports it
- **THEN** the answer text after citations are removed is exactly `Yes`

#### Scenario: Paper does not do what is asked
- **WHEN** the question is "Do they start from a pretrained checkpoint?" and the context says the model is trained from scratch
- **THEN** the answer text after citations are removed is exactly `No`

#### Scenario: Missing information
- **WHEN** the retrieved context does not contain the information asked for
- **THEN** the answer text after citations are removed is exactly `Unanswerable`

### Requirement: Citations to source chunks
Each answer SHALL include citation markers `[n]` that refer to context blocks. The system SHALL map each marker to the cited chunk's section and paragraph provenance. Markers that do not match a context block SHALL be dropped.

#### Scenario: Citation resolved to source location
- **WHEN** an answer contains the marker [2]
- **THEN** the system returns the section name and paragraph spans of the second context chunk for that marker

#### Scenario: Invalid citation removed
- **WHEN** an answer cites [7] but only five context blocks were given
- **THEN** the [7] marker is removed and is not reported as a citation

### Requirement: Clean answer text for scoring
The system SHALL provide each answer with citation markers removed and surrounding whitespace trimmed, for use in evaluation. A bare `Yes`, `No` or `Unanswerable` answer with different casing or trailing punctuation SHALL be normalised to that exact form.

#### Scenario: Stripping citations
- **WHEN** the raw answer is "BERT and ELMo [1][3]"
- **THEN** the clean answer is "BERT and ELMo"

#### Scenario: Normalising a bare yes/no answer
- **WHEN** the raw answer is "No."
- **THEN** the clean answer is "No"

### Requirement: Reference generation modes
The system SHALL support a no-context mode, where only the question is given, and an oracle mode, where the gold evidence paragraphs are given as context. Both modes SHALL use the same answer format contract.

#### Scenario: No-context mode
- **WHEN** an answer is generated in no-context mode
- **THEN** the model receives the question and no paper content

### Requirement: Deterministic, cached LLM calls
The system SHALL call the model with deterministic settings (temperature 0). Each request and response SHALL be stored, keyed by the model name, the messages, and the parameters. An identical request SHALL be served from the store without calling the API.

#### Scenario: Repeated request served from cache
- **WHEN** an identical request is made a second time
- **THEN** the stored response is returned and no API call is made

#### Scenario: Interrupted run resumes
- **WHEN** an experiment run is interrupted and restarted
- **THEN** questions already answered are served from the cache and only the rest call the API

### Requirement: API credentials from environment
The system SHALL read the LLM API key from the environment or a local untracked configuration file. It SHALL NOT write the key to logs, results, or cached records.

#### Scenario: Missing API key
- **WHEN** generation is requested and no API key is configured
- **THEN** the system stops with an error explaining how to provide the key, before any question is processed

### Requirement: Transient API failures are retried
The system SHALL retry failed LLM calls caused by rate limits or temporary server errors, with increasing delays, up to a configured number of attempts. If all attempts fail, it SHALL record the failure for that question.

#### Scenario: Rate limit then success
- **WHEN** the first call returns a rate-limit error and the second succeeds
- **THEN** the answer from the second call is used and stored
