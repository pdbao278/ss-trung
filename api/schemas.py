from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")


def _validate_non_empty_text(value: str) -> str:
    cleaned = " ".join(_INVISIBLE_CHARS_RE.sub("", value).split())
    if not cleaned:
        raise ValueError("Text must not be empty or whitespace-only.")
    return value


class ModelInfo(BaseModel):
    """Thông tin một phiên bản mô hình đang sẵn sàng phục vụ."""

    id: str
    label: str
    model_name: str
    threshold: float


class HealthResponse(BaseModel):
    """Phản hồi kiểm tra trạng thái dịch vụ."""

    status: str
    model_name: str
    threshold: float
    default_model: str | None = None
    models: list[ModelInfo] = Field(default_factory=list)


class CheckPairRequest(BaseModel):
    """Dữ liệu đầu vào cho API so sánh 2 câu hỏi."""

    question_1: str = Field(..., description="Câu hỏi tiếng Việt thứ nhất.")
    question_2: str = Field(..., description="Câu hỏi tiếng Việt thứ hai.")
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    model_id: str | None = Field(default=None, description="ID phiên bản mô hình muốn sử dụng.")

    @field_validator("question_1", "question_2")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class CheckPairResponse(BaseModel):
    """Kết quả trả về khi so sánh 2 câu hỏi."""

    question_1: str
    question_2: str
    similarity_score: float
    is_duplicate: bool
    threshold: float
    latency_ms: float
    model_id: str | None = None
