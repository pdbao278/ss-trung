from __future__ import annotations

import pytest

from src.config import PreprocessingConfig
from src.inference import DuplicateDetector, PairCheckResult
from src.preprocessing import TextPreprocessor
from tests.conftest import FakeCrossEncoder


def _make_detector(threshold: float = 0.7) -> DuplicateDetector:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    cross_encoder = FakeCrossEncoder(threshold=threshold)
    return DuplicateDetector(preprocessor=preprocessor, cross_encoder=cross_encoder)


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
    with pytest.raises(ValueError, match="rỗng"):
        detector.check_pair("   ", "Hỏi hợp lệ?")


def test_check_pair_respects_threshold_override() -> None:
    detector = _make_detector(threshold=0.9)
    res_low = detector.check_pair("Học Python ở đâu?", "Học Python tại đâu?", threshold=0.1)
    assert res_low.threshold == pytest.approx(0.1)
    assert res_low.is_duplicate is True

    with pytest.raises(ValueError, match="finite"):
        detector.check_pair("Câu 1?", "Câu 2?", threshold=float("nan"))
