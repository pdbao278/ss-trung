from __future__ import annotations

import json

import httpx
import pytest

from app.client import ApiClientError, DetectorApiClient


def test_client_health_and_check_pair_payloads() -> None:
    seen_requests: list[tuple[str, str, dict[str, object] | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8")) if request.content else None
        seen_requests.append((request.method, request.url.path, payload))
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "model_name": "vinai/phobert-base-v2",
                    "threshold": 0.8426,
                },
            )
        if request.url.path == "/api/v1/check-pair":
            return httpx.Response(
                200,
                json={
                    "question_1": payload["question_1"],
                    "question_2": payload["question_2"],
                    "similarity_score": 0.91,
                    "is_duplicate": True,
                    "threshold": 0.8426,
                    "latency_ms": 4.2,
                },
            )
        return httpx.Response(404, json={"detail": "Not found"})

    client = DetectorApiClient(
        base_url="http://testserver",
        transport=httpx.MockTransport(_handler),
    )

    health = client.health()
    assert health["status"] == "ok"

    pair = client.check_pair("Hỏi 1?", "Hỏi 2?", threshold=0.6)
    assert pair["is_duplicate"] is True

    assert [r[:2] for r in seen_requests] == [
        ("GET", "/health"),
        ("POST", "/api/v1/check-pair"),
    ]
    assert seen_requests[1][2] == {
        "question_1": "Hỏi 1?",
        "question_2": "Hỏi 2?",
        "threshold": 0.6,
    }

    pair_with_model = client.check_pair("Hỏi 1?", "Hỏi 2?", model_id="lan2_v2")
    assert pair_with_model["is_duplicate"] is True
    assert seen_requests[2][2] == {
        "question_1": "Hỏi 1?",
        "question_2": "Hỏi 2?",
        "model_id": "lan2_v2",
    }


def test_client_raises_friendly_api_error_on_connection_and_http_errors() -> None:
    def _failing_network(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    offline_client = DetectorApiClient(
        base_url="http://127.0.0.1:9999",
        transport=httpx.MockTransport(_failing_network),
    )
    with pytest.raises(ApiClientError, match="Không thể kết nối"):
        offline_client.health()

    def _error_response(_: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "Dữ liệu không hợp lệ"})

    error_client = DetectorApiClient(
        base_url="http://testserver",
        transport=httpx.MockTransport(_error_response),
    )
    with pytest.raises(ApiClientError, match="HTTP 422"):
        error_client.check_pair("a", "b")
