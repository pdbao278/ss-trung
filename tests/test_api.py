from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import PreprocessingConfig
from src.indexer import FaissIndex
from src.inference import DuplicateDetector
from src.preprocessing import TextPreprocessor
from tests.conftest import FakeCrossEncoder, FakeEncoder


def _build_test_client() -> TestClient:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    encoder = FakeEncoder(dim=16)
    index = FaissIndex(dim=16)
    seed_questions = [
        "Học lập trình Python cơ bản ở đâu?",
        "Cách nấu phở bò Hà Nội ngon?",
        "Giá vé máy bay đi Đà Nẵng bao nhiêu?",
    ]
    embs = encoder.encode(preprocessor.process_batch(seed_questions), normalize_embeddings=True)
    index.add(
        embs,
        [
            {"question_id": idx, "raw_text": q, "processed_text": preprocessor.process(q)}
            for idx, q in enumerate(seed_questions)
        ],
    )
    detector = DuplicateDetector(
        preprocessor=preprocessor,
        encoder=encoder,
        index=index,
        threshold=0.65,
    )
    app = create_app(detector=detector, model_name="fake-sbert")
    return TestClient(app)


def test_health_endpoint_returns_model_threshold_and_index_count() -> None:
    client = _build_test_client()
    resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "fake-sbert"
    assert body["threshold"] == pytest.approx(0.65)
    assert body["index_size"] == 3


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
            "question_2": "Học Python nâng cao",
            "threshold": 0.99,
        },
    )
    assert strict.status_code == 200
    assert strict.json()["is_duplicate"] is False


def test_search_duplicates_returns_ranked_candidates_and_rejects_bad_top_k() -> None:
    client = _build_test_client()

    bad = client.post("/api/v1/search-duplicates", json={"query": "Học Python", "top_k": 0})
    assert bad.status_code == 422

    empty_q = client.post("/api/v1/search-duplicates", json={"query": "\u200b  ", "top_k": 3})
    assert empty_q.status_code == 422

    resp = client.post(
        "/api/v1/search-duplicates",
        json={"query": "Học lập trình Python cơ bản ở đâu?", "top_k": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "Học lập trình Python cơ bản ở đâu?"
    assert body["threshold"] == pytest.approx(0.65)
    assert body["latency_ms"] >= 0.0
    assert len(body["candidates"]) == 2
    assert body["candidates"][0]["raw_text"] == "Học lập trình Python cơ bản ở đâu?"
    assert body["candidates"][0]["is_duplicate"] is True


def test_index_add_adds_question_and_makes_it_searchable() -> None:
    client = _build_test_client()

    bad = client.post("/api/v1/index/add", json={"question": "   "})
    assert bad.status_code == 422

    add_resp = client.post(
        "/api/v1/index/add",
        json={
            "question": "Thủ tục làm hộ chiếu trực tuyến như thế nào?",
            "metadata": {"source": "manual_test"},
        },
    )
    assert add_resp.status_code == 200
    added = add_resp.json()
    assert added["id"] == 3
    assert added["raw_text"] == "Thủ tục làm hộ chiếu trực tuyến như thế nào?"
    assert added["index_size"] == 4

    search_resp = client.post(
        "/api/v1/search-duplicates",
        json={"query": "Thủ tục làm hộ chiếu trực tuyến?", "top_k": 1},
    )
    assert search_resp.status_code == 200
    assert (
        search_resp.json()["candidates"][0]["raw_text"]
        == "Thủ tục làm hộ chiếu trực tuyến như thế nào?"
    )


def test_api_handles_vietnamese_nfd_nfc_equivalence_and_extra_whitespace() -> None:
    import unicodedata

    client = _build_test_client()
    q_nfc = unicodedata.normalize("NFC", "Cách nấu phở bò Hà Nội ngon?")
    q_nfd = unicodedata.normalize("NFD", "  Cách   nấu phở bò Hà Nội ngon? \n")

    resp = client.post(
        "/api/v1/check-pair",
        json={"question_1": q_nfc, "question_2": q_nfd},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["similarity_score"] == pytest.approx(1.0, abs=1e-5)
    assert body["is_duplicate"] is True


def test_api_returns_503_when_detector_is_uninitialized() -> None:
    app = create_app(detector=None, model_name="uninitialized")
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 503
    assert "not initialized" in resp.json()["detail"].lower()


def test_api_maps_detector_value_error_to_422() -> None:
    class _FailingDetector:
        threshold = 0.5
        index = FaissIndex(dim=16)

        def check_pair(self, q1: str, q2: str, threshold: float | None = None) -> object:
            raise ValueError("Invalid question pair")

        def search_duplicates(
            self, query: str, top_k: int = 5, threshold: float | None = None
        ) -> object:
            raise ValueError("Invalid query")

        def add_question(self, question: str, metadata: dict[str, object] | None = None) -> object:
            raise ValueError("Invalid new question")

    app = create_app(detector=_FailingDetector(), model_name="failing-fake")  # type: ignore[arg-type]
    client = TestClient(app)

    r1 = client.post("/api/v1/check-pair", json={"question_1": "A?", "question_2": "B?"})
    r2 = client.post("/api/v1/search-duplicates", json={"query": "A?", "top_k": 3})
    r3 = client.post("/api/v1/index/add", json={"question": "A?"})

    assert r1.status_code == 422
    assert r2.status_code == 422
    assert r3.status_code == 422


def test_lifespan_initializes_detector_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from api import main as api_main

    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    fake_detector = DuplicateDetector(
        preprocessor=preprocessor,
        encoder=FakeEncoder(dim=16),
        index=FaissIndex(dim=16),
        threshold=0.58,
    )
    monkeypatch.setattr(
        api_main.DuplicateDetector,
        "from_config",
        classmethod(lambda cls, cfg_path, load_index=True: fake_detector),
    )

    app = create_app(detector=None, config_path="configs/train_config.yaml")
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["threshold"] == pytest.approx(0.58)
        assert body["index_size"] == 0


def test_api_cross_encoder_mode_health_symmetry_and_rerank() -> None:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    encoder = FakeEncoder(dim=16)
    index = FaissIndex(dim=16)
    seed_questions = [
        "Học lập trình Python ở đâu?",
        "Không được học lập trình Python ở đâu?",
        "Giá vé máy bay đi Đà Nẵng bao nhiêu?",
    ]
    index.add(
        encoder.encode(preprocessor.process_batch(seed_questions), normalize_embeddings=True),
        [{"raw_text": q, "processed_text": q} for q in seed_questions],
    )
    ce = FakeCrossEncoder(threshold=0.55)
    detector = DuplicateDetector(
        preprocessor=preprocessor,
        encoder=encoder,
        index=index,
        threshold=0.8,
        cross_encoder=ce,
        candidate_k=20,
    )
    app = create_app(detector=detector, model_name="sbert-v1")
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["mode"] == "cross_encoder"
    assert health["cross_encoder_ready"] is True
    assert health["cross_encoder_model"] == "fake-phobert-cross-encoder"
    assert health["threshold"] == pytest.approx(0.55)

    p1 = client.post(
        "/api/v1/check-pair",
        json={"question_1": "Học lập trình Python ở đâu?", "question_2": "Học Python ở đâu?"},
    ).json()
    p2 = client.post(
        "/api/v1/check-pair",
        json={"question_1": "Học Python ở đâu?", "question_2": "Học lập trình Python ở đâu?"},
    ).json()
    assert p1["similarity_score"] == pytest.approx(p2["similarity_score"])

    search = client.post(
        "/api/v1/search-duplicates",
        json={"query": "Học lập trình Python ở đâu?", "top_k": 2},
    ).json()
    assert search["candidates"][0]["raw_text"] == "Học lập trình Python ở đâu?"
    assert search["candidates"][0]["score"] > search["candidates"][1]["score"]


def test_api_lifespan_fails_fast_when_cross_encoder_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("VIQP_CROSS_ENCODER", str(tmp_path / "nonexistent_ce"))
    app = create_app(detector=None, config_path="configs/train_config.yaml")
    with pytest.raises(FileNotFoundError, match="Cross-encoder"):
        with TestClient(app):
            pass
