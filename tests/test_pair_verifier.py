from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src import pair_verifier
from src.indexer import FaissIndex
from src.inference import DuplicateDetector
from src.pair_verifier import PairVerifier, verifier_fingerprint
from src.preprocessing import TextPreprocessor
from src.train_pair_verifier import load_pairs


class _Verifier:
    threshold = 0.7

    def predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return np.array([0.9 if second == "cùng ý" else 0.2 for _, second in pairs])


def test_pair_and_search_use_verifier_scores(simple_preprocessor, fake_encoder) -> None:
    query = "câu gốc"
    index = FaissIndex(dim=16)
    vector = fake_encoder.encode([query], normalize_embeddings=True)[0]
    index.add(np.stack([vector, -vector]), [{"raw_text": "khác ý"}, {"raw_text": "cùng ý"}])
    detector = DuplicateDetector(
        simple_preprocessor, fake_encoder, index, threshold=0.55, verifier=_Verifier()
    )

    with TestClient(create_app(detector=detector)) as client:
        assert client.get("/health").json()["threshold"] == pytest.approx(0.7)
        pair = client.post(
            "/api/v1/check-pair", json={"question_1": query, "question_2": "khác ý"}
        ).json()
        assert pair["similarity_score"] == pytest.approx(0.2)
        assert pair["is_duplicate"] is False
        search = client.post(
            "/api/v1/search-duplicates", json={"query": query, "top_k": 1, "threshold": 0.95}
        ).json()
        assert search["candidates"][0]["raw_text"] == "cùng ý"
        assert search["candidates"][0]["score"] == pytest.approx(0.9)
        assert search["candidates"][0]["is_duplicate"] is False


def test_dataset_rejects_overlap_after_preprocessing(tmp_path: Path, simple_preprocessor) -> None:
    data = tmp_path / "pairs.json"
    data.write_text(
        json.dumps(
            {
                "train": [["scope", "hồ sơ", "giấy tờ", "thời hạn"]],
                "validation": [["scope", "  hồ   sơ ", "tệp", "tên"]],
                "test": [["time", "một", "hai", "ba"]],
                "examples": [["time", "bốn", "năm", "sáu"]],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap.*validation"):
        load_pairs(data, simple_preprocessor)


def test_artifact_rejects_different_checkpoint(
    tmp_path: Path, simple_preprocessor: TextPreprocessor, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = SimpleNamespace(size=2, max_length=128)
    monkeypatch.setattr(pair_verifier, "PairFeatureEncoder", lambda _encoder: features)
    for name in (
        "model.safetensors",
        "config.json",
        "vocab.txt",
        "bpe.codes",
        "tokenizer_config.json",
    ):
        (tmp_path / name).write_text(name, encoding="utf-8")

    fingerprint = verifier_fingerprint(tmp_path, simple_preprocessor, features.max_length)
    artifact = tmp_path / "pair_verifier.json"
    PairVerifier(features, np.array([1.0, -1.0]), 0.0, 0.7).write(artifact, fingerprint)
    loaded = PairVerifier.load(artifact, None, tmp_path, simple_preprocessor)
    assert loaded.threshold == pytest.approx(0.7)
    assert loaded.score_features(np.array([[2.0, 1.0]]), [("a", "b")])[0] == pytest.approx(0.731059)

    (tmp_path / "model.safetensors").write_text("changed weights", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        PairVerifier.load(artifact, None, tmp_path, simple_preprocessor)
