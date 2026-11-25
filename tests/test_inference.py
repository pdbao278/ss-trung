from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from src.config import PreprocessingConfig
from src.indexer import FaissIndex
from src.inference import DuplicateDetector, PairCheckResult, SearchCandidate
from src.preprocessing import TextPreprocessor
from tests.conftest import FakeEncoder


class _ReverseReranker:
    """Test double verifying RerankerProtocol integration."""

    def rerank(self, query: str, candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        del query
        reversed_items = list(reversed(candidates))
        for idx, item in enumerate(reversed_items):
            item = dict(item)
            item["score"] = 0.99 - idx * 0.1
            reversed_items[idx] = item
        return reversed_items


def _make_detector(
    threshold: float = 0.6,
    use_word_segmentation: bool = False,
    reranker: _ReverseReranker | None = None,
) -> DuplicateDetector:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=use_word_segmentation,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    encoder = FakeEncoder(dim=16)
    index = FaissIndex(dim=16)

    seed_questions = [
        "Học lập trình Python cơ bản ở đâu?",
        "Cách nấu phở bò Hà Nội ngon?",
        "Giá vé máy bay đi Đà Nẵng bao nhiêu?",
    ]
    embs = encoder.encode(preprocessor.process_batch(seed_questions), normalize_embeddings=True)
    index.add(
        embs,
        [
            {"question_id": idx, "raw_text": q, "processed_text": preprocessor.process(q)}
            for idx, q in enumerate(seed_questions)
        ],
    )
    return DuplicateDetector(
        preprocessor=preprocessor,
        encoder=encoder,
        index=index,
        threshold=threshold,
        reranker=reranker,
    )


def test_check_pair_detects_duplicate_and_non_duplicate() -> None:
    detector = _make_detector(threshold=0.7)

    dup = detector.check_pair(
        "Học lập trình Python cơ bản ở đâu?",
        "  Học   lập trình Python cơ bản ở đâu? ",
    )
    assert isinstance(dup, PairCheckResult)
    assert dup.similarity_score == pytest.approx(1.0, abs=1e-5)
    assert dup.is_duplicate is True
    assert dup.threshold == pytest.approx(0.7)

    non_dup = detector.check_pair(
        "Học lập trình Python cơ bản ở đâu?",
        "Cách nấu phở bò Hà Nội ngon?",
    )
    assert non_dup.similarity_score < 0.7
    assert non_dup.is_duplicate is False


def test_check_pair_rejects_empty_questions() -> None:
    detector = _make_detector()
    with pytest.raises(ValueError, match="non-empty"):
        detector.check_pair("   ", "Hỏi hợp lệ?")


def test_search_duplicates_returns_ranked_candidates_with_threshold_override() -> None:
    detector = _make_detector(threshold=0.95)

    results = detector.search_duplicates("Học Python cơ bản", top_k=2, threshold=0.4)
    assert len(results) == 2
    assert all(isinstance(r, SearchCandidate) for r in results)
    assert results[0].raw_text == "Học lập trình Python cơ bản ở đâu?"
    assert results[0].is_duplicate is True


def test_search_duplicates_applies_optional_reranker() -> None:
    detector = _make_detector(threshold=0.5, reranker=_ReverseReranker())
    results = detector.search_duplicates("Học Python", top_k=2)

    assert len(results) == 2
    assert results[0].score == pytest.approx(0.99)
    assert results[0].raw_text != "Học lập trình Python cơ bản ở đâu?"


def test_add_question_indexes_new_item_immediately() -> None:
    detector = _make_detector(threshold=0.7)
    before = detector.index.ntotal

    added = detector.add_question(
        "  Thủ tục làm hộ chiếu online ra sao? ",
        metadata={"cluster_id": 99},
    )
    assert detector.index.ntotal == before + 1
    assert added["raw_text"] == "Thủ tục làm hộ chiếu online ra sao?"
    assert added["cluster_id"] == 99

    results = detector.search_duplicates("Thủ tục làm hộ chiếu online?", top_k=1)
    assert results[0].raw_text == "Thủ tục làm hộ chiếu online ra sao?"
    assert results[0].is_duplicate is True


def test_add_question_rejects_empty_text() -> None:
    detector = _make_detector()
    with pytest.raises(ValueError, match="empty"):
        detector.add_question("\u200b   ")


def test_search_duplicates_handles_empty_index_and_invalid_top_k() -> None:
    prep = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    detector = DuplicateDetector(
        preprocessor=prep,
        encoder=FakeEncoder(dim=16),
        index=FaissIndex(dim=16),
        threshold=0.5,
    )
    assert detector.search_duplicates("Hỏi bất kỳ?", top_k=5) == []

    with pytest.raises(ValueError, match="top_k"):
        detector.search_duplicates("Hỏi bất kỳ?", top_k=0)

    assert isinstance(np.zeros(1), np.ndarray)
