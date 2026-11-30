from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class ApiClientError(RuntimeError):
    """Lỗi thân thiện khi không kết nối được tới FastAPI backend hoặc API trả về lỗi."""


@dataclass
class DetectorApiClient:
    """HTTP client kết nối tới dịch vụ so sánh 2 câu hỏi."""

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
        """Lấy trạng thái backend, tên mô hình và ngưỡng mặc định."""
        return self._request("GET", "/health")

    def check_pair(
        self,
        question_1: str,
        question_2: str,
        threshold: float | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Kiểm tra 2 câu hỏi có trùng ý nghĩa hay không."""
        payload: dict[str, Any] = {
            "question_1": question_1,
            "question_2": question_2,
        }
        if threshold is not None:
            payload["threshold"] = float(threshold)
        if model_id is not None:
            payload["model_id"] = model_id
        return self._request("POST", "/api/v1/check-pair", json_payload=payload)
