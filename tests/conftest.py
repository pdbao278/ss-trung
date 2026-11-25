from __future__ import annotations

import hashlib
from collections.abc import Sequence

import faiss  # noqa: F401 - Load FAISS DLL before numpy/scipy/torch on Windows.
import numpy as np
import pytest

from src.config import PreprocessingConfig
from src.preprocessing import TextPreprocessor


class FakeEncoder:
    """Deterministic lightweight encoder producing L2-normalized vectors for fast tests."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.encode_calls: int = 0

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del batch_size, show_progress_bar
        self.encode_calls += 1
        vectors = np.zeros((len(sentences), self.dim), dtype=np.float32)

        for row_idx, text in enumerate(sentences):
            tokens = text.lower().replace("_", " ").split()
            if not tokens:
                vectors[row_idx, 0] = 1.0
                continue
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
                bucket = int.from_bytes(digest, "little") % self.dim
                vectors[row_idx, bucket] += 1.0

        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            vectors = vectors / norms
        return vectors


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder(dim=16)


@pytest.fixture
def simple_preprocessor() -> TextPreprocessor:
    return TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
