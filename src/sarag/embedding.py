"""The retrieval embedding model (design D3/D4).

One model, ``BAAI/bge-base-en-v1.5``, is used for every length measurement
(through its tokenizer, see :mod:`sarag.tokens`), for `SEM` sentence embeddings,
and for dense retrieval. The model revision is pinned so results stay fixed.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
EMBEDDING_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"


class Embedder:
    """L2-normalised bge embeddings, computed in fixed-size batches in input order."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        revision: str = EMBEDDING_REVISION,
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import

        self.model_name = model_name
        self.revision = revision
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, revision=revision, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` as rows of a float32 array with unit L2 norm."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    __call__ = encode

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())


@lru_cache(maxsize=1)
def default_embedder() -> Embedder:
    """Shared embedder instance (the model is loaded once per process)."""
    return Embedder()
