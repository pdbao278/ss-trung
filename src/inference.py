from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from src.config import load_cross_encoder_config
from src.preprocessing import TextPreprocessor


class CrossEncoderProtocol(Protocol):
    """Giao thức tối thiểu cho Cross-Encoder dùng khi so sánh 2 câu."""

    threshold: float
    model_name: str

    def predict(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> np.ndarray: ...


@dataclass(frozen=True)
class PairCheckResult:
    """Kết quả kiểm tra trùng lặp giữa 2 câu hỏi."""

    question_1: str
    question_2: str
    similarity_score: float
    is_duplicate: bool
    threshold: float


class DuplicateDetector:
    """Bộ kiểm tra 2 câu hỏi tiếng Việt có trùng ý hay không bằng Cross-Encoder."""

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        cross_encoder: CrossEncoderProtocol,
        threshold: float | None = None,
    ) -> None:
        active_threshold = cross_encoder.threshold if threshold is None else float(threshold)
        if not math.isfinite(active_threshold):
            raise ValueError(f"threshold must be a finite number, got {active_threshold}")
        self.preprocessor = preprocessor
        self.cross_encoder = cross_encoder
        self.threshold = active_threshold

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/cross_encoder_config.yaml",
    ) -> DuplicateDetector:
        """Khởi tạo DuplicateDetector từ file cấu hình Cross-Encoder và checkpoint đã lưu."""
        import torch

        from src.cross_encoder import PhoBERTCrossEncoder

        cfg = load_cross_encoder_config(config_path)
        preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
        model_dir = Path(os.getenv("VIQP_CROSS_ENCODER") or cfg.model.best_model_dir)
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy checkpoint Cross-Encoder: {model_dir}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cross_encoder = PhoBERTCrossEncoder.load(
            model_dir,
            preprocessor=preprocessor,
            expected_max_length=cfg.model.max_length,
            expected_truncation=cfg.model.truncation,
            expected_symmetry_mode=cfg.model.symmetry_mode,
            device=device,
            fp16=cfg.training.stage1.fp16,
        )
        return cls(preprocessor=preprocessor, cross_encoder=cross_encoder)

    def check_pair(
        self,
        question_1: str,
        question_2: str,
        threshold: float | None = None,
    ) -> PairCheckResult:
        """Kiểm tra hai câu hỏi tiếng Việt có trùng ý hay không."""
        clean_1 = self.preprocessor.clean(question_1)
        clean_2 = self.preprocessor.clean(question_2)
        if not clean_1 or not clean_2:
            raise ValueError("Cả hai câu hỏi phải có nội dung khác rỗng.")

        active_threshold = self.threshold if threshold is None else float(threshold)
        if not math.isfinite(active_threshold):
            raise ValueError(f"threshold must be a finite number, got {active_threshold}")

        if clean_1 == clean_2:
            return PairCheckResult(
                question_1=clean_1,
                question_2=clean_2,
                similarity_score=1.0,
                is_duplicate=1.0 >= active_threshold,
                threshold=active_threshold,
            )

        score = float(self.cross_encoder.predict([(clean_1, clean_2)])[0])
        return PairCheckResult(
            question_1=clean_1,
            question_2=clean_2,
            similarity_score=score,
            is_duplicate=score >= active_threshold,
            threshold=active_threshold,
        )
