"""On-disk caches (design D4).

:class:`EmbeddingCache` stores chunk embeddings, one ``.npz`` file per
(strategy, strategy-params hash, document) under a directory for the embedding
model::

    <root>/<model id>/<strategy>/<params hash>/<doc id>.npz

Each file also stores a fingerprint of the embedded texts. If the chunker
produces different texts under the same key (for example, after a code
change), the fingerprint no longer matches and the embeddings are recomputed,
so a stale entry is never returned.

:class:`LLMCache` stores LLM requests and responses in SQLite (design D6),
keyed by ``sha256(model, messages, params)``. Only the request (model,
messages, params) and the response are stored; the API key is never part of
either.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import threading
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


# --- LLM request/response cache -------------------------------------------------

DEFAULT_LLM_CACHE_PATH = Path("cache/llm/requests.sqlite")


def llm_request_key(model: str, messages: Sequence[Mapping[str, Any]], params: Mapping[str, Any]) -> str:
    """``sha256`` of the canonical JSON of (model, messages, params)."""
    payload = json.dumps(
        {"model": model, "messages": list(messages), "params": dict(params)},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMCache:
    """LLM responses in SQLite, keyed by :func:`llm_request_key`.

    Safe to share between threads of one process. ``hits`` and ``misses`` count
    lookups since the object was created. A stored entry is never overwritten,
    so the first response for a request stays fixed.
    """

    _SCHEMA = """
        CREATE TABLE IF NOT EXISTS responses (
            key        TEXT PRIMARY KEY,
            model      TEXT NOT NULL,
            request    TEXT NOT NULL,
            response   TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """

    def __init__(self, path: str | Path = DEFAULT_LLM_CACHE_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        with self._lock, self._conn:
            self._conn.execute(self._SCHEMA)
        self.hits = 0
        self.misses = 0

    def get(
        self, model: str, messages: Sequence[Mapping[str, Any]], params: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        key = llm_request_key(model, messages, params)
        with self._lock:
            row = self._conn.execute(
                "SELECT response FROM responses WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
        return json.loads(row[0])

    def put(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        response: Mapping[str, Any],
    ) -> None:
        key = llm_request_key(model, messages, params)
        request = json.dumps(
            {"model": model, "messages": list(messages), "params": dict(params)},
            ensure_ascii=False,
        )
        now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO responses (key, model, request, response, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (key, model, request, json.dumps(dict(response), ensure_ascii=False), now),
            )

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
