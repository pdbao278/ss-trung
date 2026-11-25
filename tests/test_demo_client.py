from __future__ import annotations

import json

import httpx
import pytest

from app.client import ApiClientError, DetectorApiClient


def test_client_health_check_pair_search_and_add_payloads() -> None:
    seen_requests: list[tuple[str, str, dict[str, object] | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8")) if request.content else None
        seen_requests.append((request.method, request.url.path, payload))
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "model_name": "sbert",
                    "threshold": 0.58,
                    "index_size": 100,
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
                    "threshold": 0.58,
                    "latency_ms": 4.2,
                },
            )
        if request.url.path == "/api/v1/search-duplicates":
            return httpx.Response(
                200,
                json={
                    "query": payload["query"],
                    "threshold": 0.6,
                    "candidates": [],
                    "latency_ms": 5.1,
                },
            )
        if request.url.path == "/api/v1/index/add":
            return httpx.Response(
                200,
                json={
                    "id": 100,
                    "raw_text": payload["question"],
                    "processed_text": payload["question"],
                    "index_size": 101,
                    "latency_ms": 3.0,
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

    search = client.search_duplicates("Hỏi tìm kiếm?", top_k=3, threshold=0.6)
    assert search["threshold"] == pytest.approx(0.6)

    added = client.add_question("Câu mới?", metadata={"tag": "demo"})
    assert added["index_size"] == 101

    assert [r[:2] for r in seen_requests] == [
        ("GET", "/health"),
        ("POST", "/api/v1/check-pair"),
        ("POST", "/api/v1/search-duplicates"),
        ("POST", "/api/v1/index/add"),
    ]
    assert seen_requests[1][2] == {
        "question_1": "Hỏi 1?",
        "question_2": "Hỏi 2?",
        "threshold": 0.6,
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

    def _validation_error(_: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "Text must not be empty"})

    err_client = DetectorApiClient(
        base_url="http://testserver",
        transport=httpx.MockTransport(_validation_error),
    )
    with pytest.raises(ApiClientError, match="422"):
        err_client.check_pair(" ", "b")


def test_client_optional_fields_and_non_json_or_timeout_errors() -> None:
    captured: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/check-pair":
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            return httpx.Response(
                200,
                json={
                    "question_1": body["question_1"],
                    "question_2": body["question_2"],
                    "similarity_score": 0.42,
                    "is_duplicate": False,
                    "threshold": 0.58,
                    "latency_ms": 2.0,
                },
            )
        if request.url.path == "/api/v1/search-duplicates":
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            return httpx.Response(
                200,
                json={
                    "query": body["query"],
                    "threshold": 0.58,
                    "candidates": [],
                    "latency_ms": 1.5,
                },
            )
        if request.url.path == "/api/v1/index/add":
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "raw_text": body["question"],
                    "processed_text": body["question"],
                    "index_size": 2,
                    "latency_ms": 1.1,
                },
            )
        if request.url.path == "/plain-500":
            return httpx.Response(500, text="Internal Server Error")
        return httpx.Response(200, json=["unexpected", "list"])

    client = DetectorApiClient(
        base_url="http://testserver", transport=httpx.MockTransport(_handler)
    )
    client.check_pair("A?", "B?")
    client.search_duplicates("C?")
    client.add_question("D?")

    assert "threshold" not in captured[0]
    assert "threshold" not in captured[1]
    assert captured[2]["metadata"] == {}

    with pytest.raises(ApiClientError, match="500"):
        client._request("GET", "/plain-500")
    with pytest.raises(ApiClientError, match="JSON object"):
        client._request("GET", "/list")

    def _timeout_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    timeout_client = DetectorApiClient(
        base_url="http://testserver",
        transport=httpx.MockTransport(_timeout_handler),
    )
    with pytest.raises(ApiClientError, match="Không thể kết nối"):
        timeout_client.health()


def test_demo_helpers_handle_offline_backend_cleanly() -> None:
    from app.demo import fetch_backend_health, parse_metadata_input

    def _failing(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    offline_client = DetectorApiClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(_failing),
    )
    health_data, error_msg = fetch_backend_health(offline_client)
    assert health_data is None
    assert error_msg is not None
    assert "Không thể kết nối" in error_msg

    assert parse_metadata_input("") == {}
    assert parse_metadata_input("  faq_medical ") == {"source": "faq_medical"}
    assert parse_metadata_input('{"topic": "health", "id": 10}') == {"topic": "health", "id": 10}
    with pytest.raises(ValueError, match="JSON object"):
        parse_metadata_input('["not", "a", "dict"]')
