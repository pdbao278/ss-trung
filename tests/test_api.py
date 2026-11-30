from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import PreprocessingConfig
from src.inference import DuplicateDetector
from src.preprocessing import TextPreprocessor
from tests.conftest import FakeCrossEncoder


def _build_test_client() -> TestClient:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    cross_encoder = FakeCrossEncoder(threshold=0.65)
    detector = DuplicateDetector(preprocessor=preprocessor, cross_encoder=cross_encoder)
    app = create_app(detector=detector, model_name="fake-cross-encoder")
    return TestClient(app)


def test_health_endpoint_returns_model_and_threshold() -> None:
    client = _build_test_client()
    resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "fake-cross-encoder"
    assert body["threshold"] == pytest.approx(0.65)


def test_check_pair_returns_similarity_duplicate_flag_and_latency() -> None:
    client = _build_test_client()
    resp = client.post(
        "/api/v1/check-pair",
        json={
            "question_1": "Học lập trình Python cơ bản ở đâu?",
            "question_2": "  Học lập trình Python cơ bản ở đâu? ",
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["similarity_score"] == pytest.approx(1.0, abs=1e-5)
    assert body["is_duplicate"] is True
    assert body["threshold"] == pytest.approx(0.65)
    assert body["latency_ms"] >= 0.0


def test_check_pair_validates_non_empty_inputs_and_optional_threshold() -> None:
    client = _build_test_client()

    bad = client.post(
        "/api/v1/check-pair",
        json={"question_1": "   ", "question_2": "Hợp lệ?"},
    )
    assert bad.status_code == 422

    overridden = client.post(
        "/api/v1/check-pair",
        json={
            "question_1": "Học Python",
            "question_2": "Học Python",
            "threshold": 1.05,
        },
    )
    assert overridden.status_code == 422

    strict = client.post(
        "/api/v1/check-pair",
        json={
            "question_1": "Học Python cơ bản",
            "question_2": "Cách nấu phở bò",
            "threshold": 0.99,
        },
    )
    assert strict.status_code == 200
    assert strict.json()["is_duplicate"] is False


def test_multi_model_selection_endpoints() -> None:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    det_v1 = DuplicateDetector(
        preprocessor=preprocessor,
        cross_encoder=FakeCrossEncoder(threshold=0.42, model_name="fake-lan1"),
    )
    det_v2 = DuplicateDetector(
        preprocessor=preprocessor,
        cross_encoder=FakeCrossEncoder(threshold=0.95, model_name="fake-lan2"),
    )
    app = create_app(
        detectors={"lan1_v2": det_v1, "lan2_v2": det_v2},
        default_model="lan1_v2",
        model_labels={"lan1_v2": "Lần 1", "lan2_v2": "Lần 2"},
    )
    client = TestClient(app)

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    models_list = models_resp.json()
    assert [m["id"] for m in models_list] == ["lan1_v2", "lan2_v2"]
    assert models_list[1]["threshold"] == pytest.approx(0.95)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["default_model"] == "lan1_v2"
    assert len(health_resp.json()["models"]) == 2

    res_v2 = client.post(
        "/api/v1/check-pair",
        json={
            "question_1": "Tôi không thể không nhớ quê.",
            "question_2": "Tôi chẳng thể tránh khỏi việc nhớ quê.",
            "model_id": "lan2_v2",
        },
    )
    assert res_v2.status_code == 200
    body_v2 = res_v2.json()
    assert body_v2["model_id"] == "lan2_v2"
    assert body_v2["threshold"] == pytest.approx(0.95)

    missing = client.post(
        "/api/v1/check-pair",
        json={"question_1": "Câu 1", "question_2": "Câu 2", "model_id": "khong_ton_tai"},
    )
    assert missing.status_code == 404
