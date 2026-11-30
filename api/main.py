from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from api.schemas import CheckPairRequest, CheckPairResponse, HealthResponse, ModelInfo
from src.config import load_cross_encoder_runtime_config
from src.inference import DuplicateDetector

DEFAULT_MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("lan0", "Lần 0 (Baseline)", "configs/cross_encoder_config.yaml"),
    ("lan1_v2", "Lần 1 (v2 — ViePAWS)", "configs/cross_encoder_v2_config.yaml"),
    ("lan2_v2", "Lần 2 (v2 — ViePAWS + ViANLI)", "configs/cross_encoder_lan2_config.yaml"),
)


def _load_registered_detectors(
    config_path: str | Path | None = None,
) -> tuple[dict[str, DuplicateDetector], dict[str, str], str]:
    """Nạp các mô hình khả dụng từ cấu hình mặc định và biến môi trường."""
    env_cfg = os.getenv("VIQP_CROSS_ENCODER_CONFIG")
    env_ckpt = os.getenv("VIQP_CROSS_ENCODER")
    requested_cfg = Path(config_path or env_cfg or "configs/cross_encoder_v2_config.yaml")
    if config_path is not None and not requested_cfg.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {requested_cfg}")

    if env_ckpt:
        det = DuplicateDetector.from_config(requested_cfg)
        label = f"Checkpoint tùy chỉnh ({Path(env_ckpt).name})"
        return {"custom": det}, {"custom": label}, "custom"

    detectors: dict[str, DuplicateDetector] = {}
    labels: dict[str, str] = {}
    default_id: str | None = None
    requested_resolved = requested_cfg.resolve()

    for model_id, label, spec_path_str in DEFAULT_MODEL_SPECS:
        spec_path = Path(spec_path_str)
        if not spec_path.is_file():
            continue
        is_requested = spec_path.resolve() == requested_resolved
        cfg = load_cross_encoder_runtime_config(spec_path)
        if not Path(cfg.best_model_dir).is_dir():
            if is_requested and config_path is not None:
                raise FileNotFoundError(
                    f"Không tìm thấy checkpoint Cross-Encoder: {cfg.best_model_dir}"
                )
            continue
        detectors[model_id] = DuplicateDetector.from_config(spec_path)
        labels[model_id] = label
        if is_requested:
            default_id = model_id

    if default_id is None and requested_cfg.is_file():
        detectors["custom"] = DuplicateDetector.from_config(requested_cfg)
        labels["custom"] = f"Tùy chỉnh ({requested_cfg.stem})"
        default_id = "custom"

    if not detectors:
        raise FileNotFoundError(
            "Không tìm thấy checkpoint Cross-Encoder nào khả dụng trong cấu hình mặc định."
        )

    return detectors, labels, default_id or next(iter(detectors))


def create_app(
    detector: DuplicateDetector | None = None,
    model_name: str | None = None,
    config_path: str | Path | None = None,
    detectors: Mapping[str, DuplicateDetector] | None = None,
    default_model: str | None = None,
    model_labels: Mapping[str, str] | None = None,
) -> FastAPI:
    """Tạo ứng dụng FastAPI hỗ trợ kiểm tra cặp câu và chọn nhiều phiên bản mô hình."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if not app_instance.state.detectors:
            loaded_detectors, loaded_labels, loaded_default = _load_registered_detectors(
                config_path
            )
            app_instance.state.detectors = loaded_detectors
            app_instance.state.model_labels = {**loaded_labels, **dict(model_labels or {})}
            app_instance.state.default_model = default_model or loaded_default
            primary = loaded_detectors[app_instance.state.default_model]
            app_instance.state.model_name = model_name or primary.cross_encoder.model_name
        yield

    application = FastAPI(
        title="Vietnamese Duplicate Question Pair Checker API",
        version="0.3.0",
        description="API so sánh 2 câu hỏi tiếng Việt (PhoBERT Cross-Encoder).",
        lifespan=lifespan,
    )

    initial_detectors: dict[str, DuplicateDetector] = {}
    initial_labels: dict[str, str] = dict(model_labels or {})
    if detectors is not None:
        initial_detectors = dict(detectors)
    elif detector is not None:
        key = default_model or "default"
        initial_detectors = {key: detector}
        initial_labels.setdefault(key, model_name or detector.cross_encoder.model_name)

    first_id = next(iter(initial_detectors)) if initial_detectors else None
    resolved_default = default_model or first_id
    application.state.detectors = initial_detectors
    application.state.model_labels = initial_labels
    application.state.default_model = resolved_default
    primary_det = initial_detectors.get(resolved_default) if resolved_default else None
    application.state.model_name = model_name or (
        primary_det.cross_encoder.model_name if primary_det is not None else "phobert-cross-encoder"
    )

    def _get_registry() -> tuple[dict[str, DuplicateDetector], str]:
        registry: dict[str, DuplicateDetector] = application.state.detectors
        active_default: str | None = application.state.default_model
        if not registry or active_default is None or active_default not in registry:
            raise HTTPException(status_code=503, detail="Detector is not initialized.")
        return registry, active_default

    def _build_model_infos(registry: dict[str, DuplicateDetector]) -> list[ModelInfo]:
        labels_map: dict[str, str] = application.state.model_labels
        return [
            ModelInfo(
                id=mid,
                label=labels_map.get(mid, mid),
                model_name=det.cross_encoder.model_name,
                threshold=det.threshold,
            )
            for mid, det in registry.items()
        ]

    @application.get("/models", response_model=list[ModelInfo])
    def list_models() -> list[ModelInfo]:
        registry, _ = _get_registry()
        return _build_model_infos(registry)

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        registry, active_default = _get_registry()
        primary = registry[active_default]
        return HealthResponse(
            status="ok",
            model_name=str(application.state.model_name),
            threshold=primary.threshold,
            default_model=active_default,
            models=_build_model_infos(registry),
        )

    @application.post("/api/v1/check-pair", response_model=CheckPairResponse)
    def check_pair(payload: CheckPairRequest) -> CheckPairResponse:
        registry, active_default = _get_registry()
        chosen_id = payload.model_id or active_default
        det = registry.get(chosen_id)
        if det is None:
            available = ", ".join(registry.keys())
            raise HTTPException(
                status_code=404,
                detail=f"Không tìm thấy mô hình '{chosen_id}'. Các mô hình khả dụng: {available}.",
            )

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
            model_id=chosen_id,
        )

    return application


app = create_app()
