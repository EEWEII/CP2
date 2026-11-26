import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from sarag.qasper import record_to_document
from sarag.tokens import default_counter

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def counter():
    """The real bge tokenizer (loaded from the Hugging Face cache)."""
    return default_counter()


@pytest.fixture(scope="session")
def qasper_doc():
    record = json.loads((FIXTURES / "qasper_record.json").read_text(encoding="utf-8"))
    return record_to_document(record)


def hashing_embedder(texts, dim=64):
    """Deterministic bag-of-words embedder, so SEM tests need no model."""
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"\w+", text.lower()):
            vectors[row, zlib.crc32(word.encode()) % dim] += 1.0
        vectors[row, dim - 1] += 1e-3  # never a zero vector
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
