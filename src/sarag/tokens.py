"""Token lengths with the embedding model's tokenizer (chunking spec: single length measure).

Every chunk length, cap, and budget is counted in tokens of the bge tokenizer,
without special tokens ("content tokens"). The model's input limit is 512
tokens including ``[CLS]`` and ``[SEP]``, so a chunk's embedded text may hold at
most :data:`MAX_CONTENT_TOKENS` = 510 content tokens.

The bge (BERT) pre-tokenizer splits on whitespace before WordPiece, so the count
of whitespace-joined pieces equals the sum of the pieces' counts. The chunkers
rely on this when they merge paragraphs or sentences.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from sarag.embedding import EMBEDDING_MODEL, EMBEDDING_REVISION

MODEL_MAX_INPUT_TOKENS = 512
NUM_SPECIAL_TOKENS = 2  # [CLS] and [SEP]
MAX_CONTENT_TOKENS = MODEL_MAX_INPUT_TOKENS - NUM_SPECIAL_TOKENS


class TokenCounter:
    """Counts content tokens and maps tokens to character offsets."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, revision: str = EMBEDDING_REVISION):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        if tokenizer.model_max_length != MODEL_MAX_INPUT_TOKENS:
            raise ValueError(f"{model_name} has max length {tokenizer.model_max_length}")
        if tokenizer.num_special_tokens_to_add() != NUM_SPECIAL_TOKENS:
            raise ValueError(f"{model_name} adds an unexpected number of special tokens")
        # A private copy of the fast tokenizer with truncation and padding switched off,
        # so whole documents can be tokenised without warnings or silent cuts.
        self._backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
        self._backend.no_truncation()
        self._backend.no_padding()
        self.model_name = model_name
        self.max_input_tokens = MODEL_MAX_INPUT_TOKENS
        self.max_content_tokens = MAX_CONTENT_TOKENS

    def count(self, text: str) -> int:
        return len(self._backend.encode(text, add_special_tokens=False).ids)

    def count_batch(self, texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        encodings = self._backend.encode_batch(list(texts), add_special_tokens=False)
        return [len(e.ids) for e in encodings]

    def tokenize(self, text: str) -> list[str]:
        """Content token strings of ``text`` (WordPiece pieces, lower-cased)."""
        return list(self._backend.encode(text, add_special_tokens=False).tokens)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character ``(start, end)`` of every content token of ``text``, in order."""
        return list(self._backend.encode(text, add_special_tokens=False).offsets)


@lru_cache(maxsize=1)
def default_counter() -> TokenCounter:
    """Shared counter instance (the tokenizer is loaded once per process)."""
    return TokenCounter()
