# Chunking: strategies, lengths and provenance

This note describes how documents are split into chunks (`src/sarag/chunking.py`), how lengths are measured (`src/sarag/tokens.py`), and how sentences are split (`src/sarag/sentences.py`). The plan is in design D3 and the chunking spec. The behaviour described here is checked by `tests/test_chunking.py` and `tests/test_tokens.py`.

## Usage

```python
from sarag.chunking import chunk_document
chunks = chunk_document(doc, "SEC+H", {"target": 256})   # tuple[Chunk, ...]
```

- Strategies are selected by identifier: `F`, `SEM`, `P`, `SEC`, `SEC+H`. An unknown identifier raises `UnknownStrategyError`, and the error lists the valid identifiers.
- Parameters not given in config take the defaults below. Unknown or out-of-range parameters raise `InvalidParamsError`.
- Output is deterministic: the same document, strategy and parameters always give identical chunks.
- `SEM` needs a sentence embedder. If none is passed, the shared bge model is loaded.

| Strategy | Parameters (defaults) | Constraints |
|---|---|---|
| `F` | `size=256`, `overlap=50` | `1 <= size <= 510`, `0 <= overlap < size` |
| `SEM` | `percentile=95`, `max_tokens=510` | `0 < percentile < 100`, `1 <= max_tokens <= 510` |
| `P` | `max_tokens=510` | `1 <= max_tokens <= 510` |
| `SEC`, `SEC+H` | `target=256`, `max_tokens=510` | `1 <= target <= max_tokens <= 510` |

## Chunk

```
Chunk(id, doc_id, strategy, index, text, prefix, n_tokens, provenance: (Span, ...))
Span(section_index, paragraph_index, start, end)
```

- `id` is `<doc_id>#<strategy>#<index>`.
- `text` is paper content only. Evidence coverage and the token budget use this field.
- `prefix` is the `SEC+H` heading context. It is empty for every other strategy.
- `embed_text` is `prefix + "\n" + text`, or just `text` when there is no prefix. It is what gets embedded and what the generator sees.
- `n_tokens` is the content-token count of `text`. The prefix is not counted.
- **Provenance.** Each span is the characters `[start, end)` of one paragraph's text. When `paragraph_index == -1` (`HEADING`), the span is instead a range of the section heading, `Section.name`.
- Joining the span texts with a blank line (`JOIN = "\n\n"`) gives `text` exactly: `provenance_text(doc, chunk.provenance) == chunk.text`. This holds for every strategy.
- A paragraph that is not split is referenced verbatim as `(0, len(text))`, so leading and trailing whitespace is kept.

## Length measure

- Every length, cap and budget is counted in **content tokens** of the `BAAI/bge-base-en-v1.5` tokenizer, pinned to revision `a5beb1e3`. Content tokens exclude special tokens.
- The model reads at most 512 input tokens, and `[CLS]` and `[SEP]` take 2 of them. A chunk's embedded text may therefore hold at most **510** content tokens (`MAX_CONTENT_TOKENS`). Every chunk is checked against this limit when it is built.
- The bge (BERT) pre-tokenizer splits on whitespace before WordPiece. So when pieces are joined with whitespace, the count of the joined text equals the sum of the pieces' counts. The chunkers use this when they merge paragraphs or sentences.

## Input views

**Structured view** (`P`, `SEC`, `SEC+H`): the document's sections and paragraphs as they are. Whitespace-only paragraphs are skipped.

**Linearised view** (`F`, `SEM`): the document as naive PDF-to-text would give it.

- Each section heading is a line of its own, followed by the section's paragraphs. All blocks are joined by a blank line.
- A nested heading shows only its last `:::` part: `Method ::: Encoder` becomes `Encoder`, which is how it appears in the PDF. A section with a blank name has no heading line.
- The paper title is not included. This matches the `SEC+H` prefix, which is also not paper content.

## Strategies

- **`F`** tokenises the whole linearised text and cuts windows of `size` tokens. Consecutive windows overlap by `overlap` tokens, and the last window may be shorter. Chunk text is the character range from the first token of a window to its last.
  - A window can start or end inside a word. For example, `embeddings` is tokenised as `em ##bed ##ding ##s`, and a window may start at `##bed`. When such a chunk's text is counted again on its own, it can come out 1-2 tokens longer than the window. On validation the maximum is 258 at `size=256`.
  - `n_tokens` always holds the recounted length, so the budget packer and the statistics use one consistent measure.
- **`SEM`** splits each linearised block into sentences and embeds them with bge (no query instruction). The distance between adjacent sentences is `1 - cosine`. A boundary is placed where that distance is strictly above the document's `percentile`-th percentile of all adjacent distances. A boundary is also placed wherever adding the next sentence would exceed `max_tokens`. Heading lines are sentences like any other, and section boundaries are not used.
- **`P`** makes one chunk per paragraph. A paragraph over `max_tokens` is split greedily at sentence boundaries into pieces that each fit.
- **`SEC`** works within one section. It merges consecutive paragraphs until adding the next one would exceed `target`, and it never crosses a section boundary.
  - A paragraph is split, at sentences, only when it alone exceeds the section's cap.
  - The section's cap is `max_tokens` minus the token length of that section's `SEC+H` prefix. This gives `SEC` and `SEC+H` identical boundaries, while the `SEC+H` embedded text still fits the model.
  - On validation the prefix is at most 82 tokens and averages 19. Only paragraphs close to 510 tokens are affected.
- **`SEC+H`** produces the same chunks as `SEC`: same provenance, same `text`, same `n_tokens`. It also sets `prefix = "<title> > <section>"`, with nested names written as `Title > Method > Encoder`. If the section name is blank, the prefix is just the title.

## Sentence splitting

The splitter is rule-based, deterministic, and needs no download.

- A sentence ends at `.`, `!` or `?`, optionally followed by closing quotes or brackets, when whitespace follows and the next text starts with an upper-case letter or a digit.
- A period does not end a sentence in these cases:
  - after a known abbreviation (`e.g.`, `i.e.`, `et al.`, `Fig.`, `Eq.`, `vs.`, ...);
  - after a single capital initial (`J. Smith`);
  - after a letter-dot token (`U.S.`).
- Decimals such as `0.9` are never split, because no whitespace follows the period.
- A single sentence longer than the cap is cut into token windows. If a window cut inside a word re-tokenises longer, the window is shrunk until it fits.

## Statistics (validation split)

Produced by `python experiments/chunk_stats.py --split validation`. The script also checks that no model input exceeds 512 tokens and that every chunk's provenance is exact, and it exits with status 1 otherwise. The full table is in `results/tables/chunk_stats_validation.md`.

| Strategy | Chunks | Chunks/paper | Mean tokens | Max tokens | Max model input |
|---|---:|---:|---:|---:|---:|
| `F` | 7,210 | 25.7 | 251.9 | 258 | 260 |
| `SEM` | 4,733 | 16.8 | 310.5 | 510 | 512 |
| `P` | 13,572 | 48.3 | 107.3 | 510 | 512 |
| `SEC` | 8,263 | 29.4 | 176.2 | 499 | 501 |
| `SEC+H` | 8,263 | 29.4 | 176.2 | 499 | 512 |

With the default percentile of 95, many `SEM` chunks end at the length cap rather than at a semantic break. The percentile is tuned on validation in task 8.1.

## Worked example (`tests/fixtures/qasper_record.json`)

The document is described in `docs/data.md`. Its linearised text (`\n\n` shown as line breaks) is:

```
Abstract
We study unit tests for loaders. Tests catch bugs early.
Introduction
Intro paragraph one is about English data.
Intro paragraph two.
Method
Encoder
  The encoder uses BERT.  
A paragraph under a section without a name.
Results
We report an F1 of 0.9 in Table 1.
```

The whole text is shorter than one window, so `F` gives a single chunk with all of it.

`SEC+H` with default parameters gives these chunks:

| Index | Prefix | Provenance | `n_tokens` |
|---:|---|---|---:|
| 0 | `A Synthetic Paper on Testing > Abstract` | `(0, 0, 0, 56)` | 13 |
| 1 | `A Synthetic Paper on Testing > Introduction` | `(1, 0, 0, 42)`, `(1, 1, 0, 20)` | 12 |
| 2 | `A Synthetic Paper on Testing > Method > Encoder` | `(3, 0, 0, 26)` | 7 |
| 3 | `A Synthetic Paper on Testing` | `(4, 0, 0, 43)` | 9 |
| 4 | `A Synthetic Paper on Testing > Results` | `(5, 0, 0, 34)` | 12 |

The two notable cases:

- Section 2 (`Method`) has no paragraphs, so it produces no chunk.
- Chunk 2 keeps the padded paragraph verbatim, as `(3, 0, 0, 26)`.

`SEC` gives the same five chunks without prefixes. `P` gives six chunks, one per paragraph.
