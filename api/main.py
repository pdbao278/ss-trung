from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from api.schemas import (
    AddQuestionRequest,
    AddQuestionResponse,
    CheckPairRequest,
    CheckPairResponse,
    HealthResponse,
    SearchCandidateOut,
    SearchDuplicatesRequest,
    SearchDuplicatesResponse,
)
from src.config import load_config
from src.inference import DuplicateDetector


def create_app(
    detector: DuplicateDetector | None = None,
    model_name: str | None = None,
    config_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI duplicate question detection app."""
    cfg_path = Path(config_path or os.getenv("VIQP_CONFIG_PATH", "configs/train_config.yaml"))

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if app_instance.state.detector is None:
            cfg = load_config(cfg_path)
            best_dir = Path(cfg.model.best_model_dir)
            resolved_name = str(best_dir) if best_dir.exists() else cfg.model.backbone_name
            app_instance.state.detector = DuplicateDetector.from_config(cfg_path, load_index=True)
            app_instance.state.model_name = model_name or resolved_name
        yield

    application = FastAPI(
        title="Vietnamese Duplicate Question Detection API",
        version="0.1.0",
        description="Sentence-BERT (PhoBERT) + FAISS duplicate question detection service.",
        lifespan=lifespan,
    )
    application.state.detector = detector
    application.state.model_name = model_name or "configured-sbert"

    def _get_detector() -> DuplicateDetector:
        det = application.state.detector
        if det is None:
            raise HTTPException(status_code=503, detail="Detector is not initialized.")
        return det

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        det = _get_detector()
        cross_encoder = getattr(det, "cross_encoder", None)
        verifier = getattr(det, "verifier", None)
        if cross_encoder is not None:
            mode = "cross_encoder"
            ce_ready = True
            ce_model = getattr(cross_encoder, "model_name", None)
        elif verifier is not None:
            mode = "pair_verifier"
            ce_ready = False
            ce_model = None
        else:
            mode = "sbert"
            ce_ready = False
            ce_model = None
        return HealthResponse(
            status="ok",
            model_name=str(application.state.model_name),
            threshold=det.threshold,
            index_size=det.index.ntotal,
            mode=mode,
            cross_encoder_ready=ce_ready,
            cross_encoder_model=ce_model,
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

    @application.post("/api/v1/search-duplicates", response_model=SearchDuplicatesResponse)
    def search_duplicates(payload: SearchDuplicatesRequest) -> SearchDuplicatesResponse:
        det = _get_detector()
        start = time.perf_counter()
        try:
            candidates = det.search_duplicates(
                payload.query,
                top_k=payload.top_k,
                threshold=payload.threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        active_threshold = det.threshold if payload.threshold is None else float(payload.threshold)
        return SearchDuplicatesResponse(
            query=det.preprocessor.clean(payload.query),
            threshold=active_threshold,
            candidates=[
                SearchCandidateOut(
                    id=c.id,
                    raw_text=c.raw_text,
                    score=c.score,
                    is_duplicate=c.is_duplicate,
                    metadata=c.metadata,
                )
                for c in candidates
            ],
            latency_ms=elapsed_ms,
        )

    @application.post("/api/v1/index/add", response_model=AddQuestionResponse)
    def add_question(payload: AddQuestionRequest) -> AddQuestionResponse:
        det = _get_detector()
        start = time.perf_counter()
        try:
            added = det.add_question(payload.question, metadata=payload.metadata)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AddQuestionResponse(
            id=int(added["id"]),
            raw_text=str(added["raw_text"]),
            processed_text=str(added["processed_text"]),
            index_size=det.index.ntotal,
            latency_ms=elapsed_ms,
        )

    return application


app = create_app()
