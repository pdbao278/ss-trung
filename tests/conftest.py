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


class FakeCrossEncoder:
    """Deterministic lightweight cross-encoder double for fast unit/integration tests."""

    def __init__(
        self,
        threshold: float = 0.5,
        temperature: float = 1.0,
        symmetry_mode: str = "canonical_sort",
        model_name: str = "fake-phobert-cross-encoder",
        preprocessor: TextPreprocessor | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.symmetry_mode = symmetry_mode
        self.model_name = model_name
        self.preprocessor = preprocessor
        self.predict_calls: int = 0

    def predict(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        del batch_size
        self.predict_calls += 1
        scores = np.zeros(len(pairs), dtype=np.float32)
        neg_words = {"không", "chưa", "chẳng", "chả"}
        for idx, (s1, s2) in enumerate(pairs):
            a = self.preprocessor.clean(s1) if self.preprocessor is not None else s1.strip()
            b = self.preprocessor.clean(s2) if self.preprocessor is not None else s2.strip()
            if a == b and a:
                scores[idx] = 1.0
                continue
            toks_a = set(a.lower().replace("_", " ").split())
            toks_b = set(b.lower().replace("_", " ").split())
            union = toks_a | toks_b
            jaccard = len(toks_a & toks_b) / len(union) if union else 0.0
            neg_a = len(toks_a & neg_words) % 2
            neg_b = len(toks_b & neg_words) % 2
            logit = 4.0 * (jaccard - 0.45) - (3.5 if neg_a != neg_b else 0.0)
            scores[idx] = float(1.0 / (1.0 + np.exp(-logit / self.temperature)))
        return scores

    def rerank(
        self, query: str, candidates: Sequence[dict[str, object]]
    ) -> list[dict[str, object]]:
        pairs = [(query, str(cand.get("raw_text", ""))) for cand in candidates]
        scores = self.predict(pairs)
        reranked = [
            {**cand, "score": float(score)} for cand, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda item: float(item["score"]), reverse=True)
        return reranked


@pytest.fixture
def fake_cross_encoder() -> FakeCrossEncoder:
    return FakeCrossEncoder()
