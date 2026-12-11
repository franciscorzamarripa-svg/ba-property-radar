"""Text embeddings. Production uses a free multilingual model that runs locally (no API key, no cost);
tests and offline runs use a deterministic hashing embedder with the same interface and dimension."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from functools import lru_cache
from typing import Protocol

import numpy as np

DIM = 384
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Multilingual MiniLM via fastembed (ONNX, CPU). Spanish and English queries land in the same space."""

    def __init__(self, model: str = DEFAULT_MODEL, batch_size: int = 64):
        from fastembed import TextEmbedding  # optional dependency: pip install ".[embed]"

        self.name = model
        self._model = TextEmbedding(model)
        self._batch = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        parallel = 0 if len(texts) >= 1000 else None  # 0 = one worker per CPU core for big batches
        vecs = np.array(list(self._model.embed(texts, batch_size=self._batch, parallel=parallel)), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-9)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


class HashingEmbedder:
    """Character-trigram hashing trick: lexical, not semantic, but deterministic and dependency-free."""

    name = "hashing-trigram-384"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for word in re.findall(r"\w+", _normalize(t)):
                w = f" {word} "
                for j in range(len(w) - 2):
                    h = int.from_bytes(hashlib.blake2b(w[j : j + 3].encode(), digest_size=4).digest(), "little")
                    out[i, h % DIM] += 1.0 if (h >> 31) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@lru_cache(maxsize=2)
def get_embedder(kind: str = "fastembed") -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder()
    raise ValueError(f"unknown embedder {kind!r}")


def to_pgvector(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in vec) + "]"
