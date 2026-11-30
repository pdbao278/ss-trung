from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from api.schemas import CheckPairRequest, CheckPairResponse, HealthResponse
from src.inference import DuplicateDetector


def create_app(
    detector: DuplicateDetector | None = None,
    model_name: str | None = None,
    config_path: str | Path | None = None,
) -> FastAPI:
    """Tạo ứng dụng FastAPI chỉ phục vụ so sánh 2 câu hỏi tiếng Việt."""
    cfg_path = Path(
        config_path
        or os.getenv("VIQP_CROSS_ENCODER_CONFIG", "configs/cross_encoder_v2_config.yaml")
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if app_instance.state.detector is None:
            det = DuplicateDetector.from_config(cfg_path)
            app_instance.state.detector = det
            app_instance.state.model_name = model_name or det.cross_encoder.model_name
        yield

    application = FastAPI(
        title="Vietnamese Duplicate Question Pair Checker API",
        version="0.2.0",
        description="API so sánh 2 câu hỏi tiếng Việt có trùng ý hay không (PhoBERT Cross-Encoder).",
        lifespan=lifespan,
    )
    application.state.detector = detector
    application.state.model_name = model_name or (
        detector.cross_encoder.model_name if detector is not None else "phobert-cross-encoder"
    )

    def _get_detector() -> DuplicateDetector:
        det = application.state.detector
        if det is None:
            raise HTTPException(status_code=503, detail="Detector is not initialized.")
        return det

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        det = _get_detector()
        return HealthResponse(
            status="ok",
            model_name=str(application.state.model_name),
            threshold=det.threshold,
        )

    @application.post("/api/v1/check-pair", response_model=CheckPairResponse)
    def check_pair(payload: CheckPairRequest) -> CheckPairResponse:
        det = _get_detector()
        start = time.perf_counter()
        try:
            result = det.check_pair(
                payload.question_1,
                payload.question_2,
                threshold=payload.threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return CheckPairResponse(
            question_1=result.question_1,
            question_2=result.question_2,
            similarity_score=result.similarity_score,
            is_duplicate=result.is_duplicate,
            threshold=result.threshold,
            latency_ms=elapsed_ms,
        )

    return application


app = create_app()
