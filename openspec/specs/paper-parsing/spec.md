# paper-parsing Specification

## Purpose

Turns research papers from QASPER records or uploaded PDF files into one common structured document (title, ordered sections, paragraphs, captions). Every later stage works on that document.

## Requirements

### Requirement: Common structured document representation
The system SHALL represent every paper as a structured document. A document has an identifier, a title, an ordered list of sections, a list of figure/table captions, and a source label (`qasper`, `pdf-parser`, or `plaintext`). Each section SHALL have an index, a name, and an ordered list of paragraphs. Each paragraph SHALL know its section index and its position in that section.

#### Scenario: Document exposes ordered structure
- **WHEN** a paper with three sections of two paragraphs each is converted
- **THEN** the document contains three sections in original order, each holding two paragraphs in original order, and each paragraph reports its section index and paragraph index

### Requirement: Conversion of QASPER records
The system SHALL convert a QASPER record into a structured document with source `qasper`. The abstract becomes section 0, named `Abstract`. Full-text sections follow in their original order, and paragraph text is kept verbatim.

#### Scenario: QASPER record with abstract and sections
- **WHEN** a QASPER record with an abstract and sections "Introduction" and "Method" is converted
- **THEN** the document has sections "Abstract", "Introduction", "Method" in that order, and paragraph texts equal the record's paragraph strings exactly

#### Scenario: Captions are preserved
- **WHEN** a QASPER record has entries in its figures and tables list
- **THEN** every caption appears in the document's caption list and none of them appears as a body paragraph

#### Scenario: Empty paragraphs are skipped
- **WHEN** a QASPER section contains an empty or whitespace-only paragraph string
- **THEN** that paragraph does not appear in the document and the other paragraphs keep their relative order

### Requirement: Structured parsing of PDF files
The system SHALL parse a research-paper PDF into a structured document with source `pdf-parser`. Detected section headings become section names and body text is grouped into paragraphs. Content from the references section onward SHALL be excluded.

#### Scenario: Parsing a typical NLP paper PDF
- **WHEN** a two-column NLP conference paper PDF is parsed
- **THEN** the document has a non-empty title, at least one section with a detected heading, and paragraphs that contain body text

#### Scenario: References are excluded
- **WHEN** a parsed PDF contains a section headed "References"
- **THEN** neither that section nor any section after it appears in the document

#### Scenario: Front matter is not body text
- **WHEN** a parsed PDF has author names, affiliations, and e-mail addresses under its title
- **THEN** the document's title is the paper title, and those lines do not appear as body paragraphs

#### Scenario: Author block moved into the body by reading order
- **WHEN** a parser's reading order places a second author's affiliation and e-mail lines inside the introduction on the first page
- **THEN** those lines do not appear as body paragraphs

### Requirement: Plain-text fallback
The system SHALL be able to extract a PDF as plain text into a document with source `plaintext`, containing a single section with no structural headings. This serves as the no-structure condition. Content from a references heading onward SHALL be excluded, as in structured parsing.

#### Scenario: Plain-text extraction
- **WHEN** a PDF is extracted in plain-text mode
- **THEN** the document contains exactly one section and its paragraphs hold the extracted text in reading order

#### Scenario: Plain-text extraction stops at the references
- **WHEN** a PDF with a "References" heading is extracted in plain-text mode
- **THEN** neither the heading nor any text after it appears in the document

### Requirement: Parsing failures are reported
The system SHALL report a clear error, and SHALL NOT return a partial document, when a file is not a readable PDF or yields no body text.

#### Scenario: Non-PDF upload
- **WHEN** a file that is not a valid PDF is given to the parser
- **THEN** the system returns an error stating that the file could not be parsed as a PDF

#### Scenario: PDF without extractable text
- **WHEN** a PDF contains no extractable text (for example, a scanned image)
- **THEN** the system returns an error stating that no text could be extracted

### Requirement: Parsed documents are cached
The system SHALL cache parsed documents by file content hash, so the same file is not parsed again.

#### Scenario: Re-uploading the same file
- **WHEN** a PDF with identical content is parsed a second time
- **THEN** the system returns the cached document without running the parser again
