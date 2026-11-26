"""On-disk caches (design D4).

:class:`EmbeddingCache` stores chunk embeddings, one ``.npz`` file per
(strategy, strategy-params hash, document) under a directory for the embedding
model::

    <root>/<model id>/<strategy>/<params hash>/<doc id>.npz

Each file also stores a fingerprint of the embedded texts. If the chunker
produces different texts under the same key (for example, after a code
change), the fingerprint no longer matches and the embeddings are recomputed,
so a stale entry is never returned.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sarag.config import config_hash
from sarag.embedding import EMBEDDING_MODEL, EMBEDDING_REVISION

DEFAULT_EMBEDDING_CACHE_DIR = Path("cache/embeddings")
DEFAULT_MODEL_ID = f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION[:12]}"

Encoder = Callable[[Sequence[str]], np.ndarray]

_SAFE_NAME = re.compile(r"^[A-Za-z0-9._+@-]+$")


def texts_fingerprint(texts: Sequence[str]) -> str:
    """SHA-256 of the exact texts, in order."""
    payload = json.dumps(list(texts), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def params_hash(params: Mapping[str, Any]) -> str:
    """Stable hash of strategy parameters (key order does not matter)."""
    return config_hash(params)


def _path_component(name: str) -> str:
    """``name`` if it is a safe file name on every OS, else a readable slug plus a hash."""
    if _SAFE_NAME.match(name) and name not in {".", ".."}:
        return name
    slug = re.sub(r"[^A-Za-z0-9._+@-]+", "_", name).strip("._")[:40]
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{digest}" if slug else digest


class EmbeddingCache:
    """Chunk embeddings on disk, keyed by (strategy, params hash, document).

    ``hits``, ``misses`` and ``computed`` (the number of texts embedded) count
    activity since the cache object was created.
    """

    def __init__(
        self, root: str | Path = DEFAULT_EMBEDDING_CACHE_DIR, model_id: str = DEFAULT_MODEL_ID
    ) -> None:
        self.root = Path(root)
        self.model_id = model_id
        self.hits = 0
        self.misses = 0
        self.computed = 0

    def path(self, strategy: str, params: Mapping[str, Any], doc_id: str) -> Path:
        return (
            self.root
            / _path_component(self.model_id)
            / _path_component(strategy)
            / params_hash(params)
            / f"{_path_component(doc_id)}.npz"
        )

    def get_or_compute(
        self,
        strategy: str,
        params: Mapping[str, Any],
        doc_id: str,
        texts: Sequence[str],
        encode: Encoder,
    ) -> np.ndarray:
        """Cached embeddings of ``texts``, computing and storing them on a miss."""
        path = self.path(strategy, params, doc_id)
        fingerprint = texts_fingerprint(texts)
        cached = self._load(path, fingerprint, len(texts))
        if cached is not None:
            self.hits += 1
            return cached

        self.misses += 1
        vectors = np.asarray(encode(list(texts)), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError(
                f"Encoder returned shape {vectors.shape} for {len(texts)} texts of {doc_id}"
            )
        self.computed += len(texts)
        self._save(path, vectors, fingerprint)
        return vectors

    @staticmethod
    def _load(path: Path, fingerprint: str, n_texts: int) -> np.ndarray | None:
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["fingerprint"]) != fingerprint:
                    return None
                vectors = np.asarray(data["vectors"], dtype=np.float32)
        except (OSError, KeyError, ValueError):
            return None  # unreadable or partial file: recompute and overwrite
        return vectors if vectors.ndim == 2 and vectors.shape[0] == n_texts else None

    @staticmethod
    def _save(path: Path, vectors: np.ndarray, fingerprint: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            np.savez(f, vectors=vectors, fingerprint=np.array(fingerprint))
        os.replace(tmp, path)  # atomic, so an interrupted run never leaves a half-written file
