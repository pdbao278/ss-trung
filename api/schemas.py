from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")


def _validate_non_empty_text(value: str) -> str:
    cleaned = " ".join(_INVISIBLE_CHARS_RE.sub("", value).split())
    if not cleaned:
        raise ValueError("Text must not be empty or whitespace-only.")
    return value


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    model_name: str
    threshold: float
    index_size: int
    mode: str = "sbert"
    cross_encoder_ready: bool = False
    cross_encoder_model: str | None = None


class CheckPairRequest(BaseModel):
    """Request payload for pairwise duplicate verification."""

    question_1: str = Field(..., description="First Vietnamese question.")
    question_2: str = Field(..., description="Second Vietnamese question.")
    threshold: float | None = Field(default=None, ge=-1.0, le=1.0)

    @field_validator("question_1", "question_2")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class CheckPairResponse(BaseModel):
    """Response payload for pairwise duplicate verification."""

    question_1: str
    question_2: str
    similarity_score: float
    is_duplicate: bool
    threshold: float
    latency_ms: float


class SearchDuplicatesRequest(BaseModel):
    """Request payload for semantic duplicate search against FAISS."""

    query: str = Field(..., description="Incoming Vietnamese question to check.")
    top_k: int = Field(default=5, ge=1, le=100)
    threshold: float | None = Field(default=None, ge=-1.0, le=1.0)

    @field_validator("query")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class SearchCandidateOut(BaseModel):
    """Single duplicate search candidate."""

    id: int
    raw_text: str
    score: float
    is_duplicate: bool
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchDuplicatesResponse(BaseModel):
    """Response payload for duplicate question search."""

    query: str
    threshold: float
    candidates: list[SearchCandidateOut]
    latency_ms: float


class AddQuestionRequest(BaseModel):
    """Request payload to append a new question to the live FAISS index."""

    question: str = Field(..., description="New question text to index.")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("question")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class AddQuestionResponse(BaseModel):
    """Response payload after indexing a new question."""

    id: int
    raw_text: str
    processed_text: str
    index_size: int
    latency_ms: float
