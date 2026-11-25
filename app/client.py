from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class ApiClientError(RuntimeError):
    """User-friendly error raised when the FastAPI backend is unreachable or returns an error."""


@dataclass
class DetectorApiClient:
    """Thin HTTP client for communicating with the FastAPI duplicate detection service."""

    base_url: str = "http://127.0.0.1:8000"
    timeout: float = 15.0
    transport: httpx.BaseTransport | None = None

    def _request(
        self,
        method: str,
        path: str,
        json_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}{path}"
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                response = client.request(method, url, json=json_payload)
        except httpx.RequestError as exc:
            raise ApiClientError(
                f"Không thể kết nối tới API server tại {self.base_url}. "
                f"Hãy đảm bảo backend FastAPI đang chạy ({exc})."
            ) from exc

        if response.status_code >= 400:
            detail: Any
            try:
                body = response.json()
                detail = body.get("detail", response.text) if isinstance(body, dict) else body
            except ValueError:
                detail = response.text
            raise ApiClientError(f"API trả về lỗi HTTP {response.status_code}: {detail}")

        data = response.json()
        if not isinstance(data, dict):
            raise ApiClientError("Phản hồi API không đúng định dạng JSON object.")
        return data

    def health(self) -> dict[str, Any]:
        """Fetch service health, active model name, default threshold, and index size."""
        return self._request("GET", "/health")

    def check_pair(
        self,
        question_1: str,
        question_2: str,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Check whether two questions are semantic duplicates."""
        payload: dict[str, Any] = {
            "question_1": question_1,
            "question_2": question_2,
        }
        if threshold is not None:
            payload["threshold"] = float(threshold)
        return self._request("POST", "/api/v1/check-pair", json_payload=payload)

    def search_duplicates(
        self,
        query: str,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Search indexed corpus for top-K duplicate candidates."""
        payload: dict[str, Any] = {
            "query": query,
            "top_k": int(top_k),
        }
        if threshold is not None:
            payload["threshold"] = float(threshold)
        return self._request("POST", "/api/v1/search-duplicates", json_payload=payload)

    def add_question(
        self,
        question: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a new question to the live FAISS index."""
        payload: dict[str, Any] = {
            "question": question,
            "metadata": dict(metadata) if metadata is not None else {},
        }
        return self._request("POST", "/api/v1/index/add", json_payload=payload)
