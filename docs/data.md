# Data: document model and QASPER mapping

This note describes the structured document model shared by the experiments and the app (`src/sarag/document.py`), and how QASPER records are mapped into it (`src/sarag/qasper.py`). The worked example at the end is the test fixture `tests/fixtures/qasper_record.json`, and the behaviour shown there is checked by `tests/test_qasper.py`.

## Document model

```
Document(id, title, sections: (Section, ...), captions: (str, ...), source)
Section(index, name, paragraphs: (Paragraph, ...))
Paragraph(section_index, index, text)
```

- `source` is one of `qasper`, `pdf-parser`, or `plaintext`.
- Indices are positions. `doc.sections[i].index == i`, and paragraph `j` of section `i` has `section_index == i` and `index == j`. Construction fails if the indices do not match the positions.
- A paragraph is addressed by `(section_index, paragraph_index)`. Chunk provenance uses the same pair.
- All objects are immutable (frozen dataclasses with tuples).
- `Document.build(id, title, [(name, [text, ...]), ...], captions, source)` assigns the indices. `doc.paragraphs()` yields all paragraphs in reading order.

## Getting the data

QASPER is loaded from Hugging Face, `allenai/qasper`, licensed CC BY 4.0. The dataset's main branch only contains a loading script (`qasper.py`), and current versions of `datasets` no longer run loading scripts. The loader therefore reads Hugging Face's auto-converted parquet branch (`refs/convert/parquet`), pinned to commit `06806e4608976fc2fac0a090ac425d5b2b29caf4` (`PARQUET_REVISION`). The first call downloads the data, and later calls use the Hugging Face cache.

```python
from sarag.qasper import load_split
papers = load_split("validation")   # list[QasperPaper(document, questions)]
```

| Split | Papers | Questions | Paragraphs (incl. abstract) | All-unanswerable questions |
|---|---:|---:|---:|---:|
| train | 888 | 2,593 | 47,770 | 271 |
| validation | 281 | 1,005 | 13,547 | 60 |
| test | 416 | 1,451 | 20,233 | 79 |

## Record to document

| QASPER field | Document model | Rule |
|---|---|---|
| `id` | `Document.id` | Verbatim (arXiv id). |
| `title` | `Document.title` | Verbatim. |
| `abstract` | Section 0, named `Abstract`, one paragraph | Verbatim. Dropped only if empty. |
| `full_text.section_name[i]` | `Section(i + 1).name` | Verbatim, including nested names such as `Method ::: Encoder`. A missing name (`null`) becomes `""`. |
| `full_text.paragraphs[i][j]` | Paragraphs of section `i + 1` | Kept verbatim, including leading and trailing whitespace. Empty or whitespace-only strings are dropped, and the remaining paragraphs are re-indexed from 0 in their original order. |
| Section with no paragraphs | `Section` with `paragraphs == ()` | Kept, so that section indices follow the record's order. These are usually parent headings of `:::` subsections. |
| `figures_and_tables[].caption` | `Document.captions` | Kept separately. Captions never become body paragraphs. |
| `figures_and_tables[].file` | not used | |

Facts about the full dataset (all three splits) that motivate these rules:

- 21,909 sections, of which 6,946 have nested `:::` names, 48 have no paragraphs, and 20 have a missing (12) or blank (8) name.
- 1,537 of 81,502 full-text paragraph strings are empty and are dropped.
- 7,665 paragraphs have leading or trailing whitespace. They are kept verbatim, so that evidence strings still match them exactly.

## Questions and annotations

Each question has an id, its paper id, the question text, and one `Annotation` per annotator. Question metadata such as `nlp_background` is not used.

**Answer type**, per annotator, uses the same precedence as the official QASPER evaluator:

| Condition (checked in order) | `AnswerType` | Reference string (`answer_text`) |
|---|---|---|
| `unanswerable` is true | `unanswerable` | `Unanswerable` |
| `extractive_spans` is non-empty | `extractive` | spans joined with `", "` |
| `free_form_answer` is non-empty | `abstractive` | the free-form answer |
| `yes_no` is not null | `yes_no` | `Yes` or `No` |
| none of the above | error | (does not occur in QASPER) |

All 7,993 annotations have an answer: 4,142 extractive, 1,931 abstractive, 1,110 yes/no, and 810 unanswerable. Annotations of the same question can have different types.

**Evidence**:

- `evidence` keeps all entries verbatim.
- `float_evidence` holds the entries containing `FLOAT SELECTED`, which refer to figures and tables. This is the same test the official evaluator uses. In QASPER the marker is always a prefix.
- `textual_evidence` holds the remaining entries.
- `highlighted_evidence` is kept but is not used for retrieval metrics.
- `Question.all_unanswerable` is true when every annotator marked the question unanswerable. Unanswerable annotations never carry evidence.

**How textual evidence relates to paragraphs.** Of the 11,663 textual evidence entries:

- 10,738 (92%) are exactly equal to a body paragraph.
- 377 are substrings of a paragraph.
- 6 contain whole paragraphs.
- 488 are section headings (counted here only when they are not also a paragraph substring). Under the Level 1 heading rule (design D5), heading entries affect 45 validation and 87 test questions.
- 60 match none of the above.

Exact paragraph-id matching would therefore miss some evidence. This is one reason the retrieval metrics use text alignment (design D5).

## Worked example (`tests/fixtures/qasper_record.json`)

The record has an abstract and five full-text sections:

- `Introduction` with three strings, one of them empty.
- `Method` with no paragraphs.
- `Method ::: Encoder` with a padded paragraph and a whitespace-only one.
- A section with a `null` name.
- `Results`.

It also has two captions and four questions. The loader produces:

| Section index | Name | Paragraphs (`index: text`) |
|---:|---|---|
| 0 | `Abstract` | `0: "We study unit tests for loaders. Tests catch bugs early."` |
| 1 | `Introduction` | `0: "Intro paragraph one is about English data."`, `1: "Intro paragraph two."` |
| 2 | `Method` | (none) |
| 3 | `Method ::: Encoder` | `0: "  The encoder uses BERT.  "` |
| 4 | `""` | `0: "A paragraph under a section without a name."` |
| 5 | `Results` | `0: "We report an F1 of 0.9 in Table 1."` |

`captions = ("Figure 1: Architecture of the system.", "Table 1: Results.")`

| Question | Annotator types | Reference strings | Textual / float evidence |
|---|---|---|---|
| `q-extractive` | extractive, abstractive | `BERT, the encoder`; `a BERT encoder` | 1 / 0; 1 / 1 |
| `q-yes-no` | yes_no, yes_no | `Yes`; `No` | 1 / 0; 0 / 1 |
| `q-unanswerable` | unanswerable | `Unanswerable` | 0 / 0 |
| `q-abstractive` | abstractive | `It reaches an F1 of 0.9.` | 0 / 1 (figure/table only) |
