from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from src.config import PreprocessingConfig
from src.indexer import FaissIndex
from src.inference import DuplicateDetector, PairCheckResult, SearchCandidate
from src.preprocessing import TextPreprocessor
from tests.conftest import FakeCrossEncoder, FakeEncoder


class _ReverseReranker:
    """Test double verifying RerankerProtocol integration."""

    def rerank(self, query: str, candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        del query
        reversed_items = list(reversed(candidates))
        for idx, item in enumerate(reversed_items):
            item = dict(item)
            item["score"] = 0.99 - idx * 0.1
            reversed_items[idx] = item
        return reversed_items


def _make_detector(
    threshold: float = 0.6,
    use_word_segmentation: bool = False,
    reranker: _ReverseReranker | None = None,
) -> DuplicateDetector:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=use_word_segmentation,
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
    return DuplicateDetector(
        preprocessor=preprocessor,
        encoder=encoder,
        index=index,
        threshold=threshold,
        reranker=reranker,
    )


def test_check_pair_detects_duplicate_and_non_duplicate() -> None:
    detector = _make_detector(threshold=0.7)

    dup = detector.check_pair(
        "Học lập trình Python cơ bản ở đâu?",
        "  Học   lập trình Python cơ bản ở đâu? ",
    )
    assert isinstance(dup, PairCheckResult)
    assert dup.similarity_score == pytest.approx(1.0, abs=1e-5)
    assert dup.is_duplicate is True
    assert dup.threshold == pytest.approx(0.7)

    non_dup = detector.check_pair(
        "Học lập trình Python cơ bản ở đâu?",
        "Cách nấu phở bò Hà Nội ngon?",
    )
    assert non_dup.similarity_score < 0.7
    assert non_dup.is_duplicate is False


def test_check_pair_rejects_empty_questions() -> None:
    detector = _make_detector()
    with pytest.raises(ValueError, match="non-empty"):
        detector.check_pair("   ", "Hỏi hợp lệ?")


def test_search_duplicates_returns_ranked_candidates_with_threshold_override() -> None:
    detector = _make_detector(threshold=0.95)

    results = detector.search_duplicates("Học Python cơ bản", top_k=2, threshold=0.4)
    assert len(results) == 2
    assert all(isinstance(r, SearchCandidate) for r in results)
    assert results[0].raw_text == "Học lập trình Python cơ bản ở đâu?"
    assert results[0].is_duplicate is True


def test_search_duplicates_applies_optional_reranker() -> None:
    detector = _make_detector(threshold=0.5, reranker=_ReverseReranker())
    results = detector.search_duplicates("Học Python", top_k=2)

    assert len(results) == 2
    assert results[0].score == pytest.approx(0.99)
    assert results[0].raw_text != "Học lập trình Python cơ bản ở đâu?"


def test_add_question_indexes_new_item_immediately() -> None:
    detector = _make_detector(threshold=0.7)
    before = detector.index.ntotal

    added = detector.add_question(
        "  Thủ tục làm hộ chiếu online ra sao? ",
        metadata={"cluster_id": 99},
    )
    assert detector.index.ntotal == before + 1
    assert added["raw_text"] == "Thủ tục làm hộ chiếu online ra sao?"
    assert added["cluster_id"] == 99

    results = detector.search_duplicates("Thủ tục làm hộ chiếu online?", top_k=1)
    assert results[0].raw_text == "Thủ tục làm hộ chiếu online ra sao?"
    assert results[0].is_duplicate is True


def test_add_question_rejects_empty_text() -> None:
    detector = _make_detector()
    with pytest.raises(ValueError, match="empty"):
        detector.add_question("\u200b   ")


def test_search_duplicates_handles_empty_index_and_invalid_top_k() -> None:
    prep = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    detector = DuplicateDetector(
        preprocessor=prep,
        encoder=FakeEncoder(dim=16),
        index=FaissIndex(dim=16),
        threshold=0.5,
    )
    assert detector.search_duplicates("Hỏi bất kỳ?", top_k=5) == []

    with pytest.raises(ValueError, match="top_k"):
        detector.search_duplicates("Hỏi bất kỳ?", top_k=0)

    with pytest.raises(ValueError, match="non-empty"):
        detector.search_duplicates("   \u200b ", top_k=1)

    assert isinstance(np.zeros(1), np.ndarray)


def test_add_question_ignores_reserved_metadata_keys() -> None:
    detector = _make_detector(threshold=0.5)
    added = detector.add_question(
        "  Hỏi mới hợp lệ? ",
        metadata={
            "id": 9999,
            "score": -9.0,
            "raw_text": "spoofed",
            "processed_text": "spoofed",
            "source_tag": "user",
        },
    )
    assert added["raw_text"] == "Hỏi mới hợp lệ?"
    assert added["processed_text"] == "Hỏi mới hợp lệ?"
    assert added["source_tag"] == "user"
    assert added["id"] != 9999

    results = detector.search_duplicates("Hỏi mới hợp lệ?", top_k=1)
    assert results[0].raw_text == "Hỏi mới hợp lệ?"
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


def test_check_pair_threshold_override_and_nan_rejection() -> None:
    detector = _make_detector(threshold=0.5)
    res = detector.check_pair("Học Python", "Học Python", threshold=1.01)
    assert res.is_duplicate is False
    assert res.threshold == pytest.approx(1.01)

    with pytest.raises(ValueError, match="threshold"):
        DuplicateDetector(
            preprocessor=detector.preprocessor,
            encoder=detector.encoder,
            index=detector.index,
            threshold=float("nan"),
        )


def test_duplicate_detector_from_config_loads_artifacts_with_fake_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import json
    import sys
    import types

    import yaml

    from tests.conftest import FakeEncoder

    class _FakeST(FakeEncoder):
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            super().__init__(dim=16)
            self.model_name = model_name
            self.device = device
            self.max_seq_length = 128

        def get_sentence_embedding_dimension(self) -> int:
            return self.dim

    fake_st_mod = types.ModuleType("sentence_transformers")
    fake_st_mod.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_mod)

    best_dir = tmp_path / "best_model"
    best_dir.mkdir()
    thr_file = tmp_path / "threshold.json"
    thr_file.write_text(json.dumps({"threshold": 0.72}), encoding="utf-8")

    idx_dir = tmp_path / "faiss_idx"
    idx = FaissIndex(dim=16)
    enc = FakeEncoder(dim=16)
    idx.add(enc.encode(["Học Python ở đâu?"]), [{"raw_text": "Học Python ở đâu?"}])
    idx.save(idx_dir)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "dataset": {
                    "name": "SCM-LAB/ViQP",
                    "source_column": "source",
                    "target_column": "target",
                    "val_ratio": 0.12,
                    "hard_negatives_per_positive": 1,
                    "eval_negatives_per_positive": 1,
                    "eval_hard_negative_ratio": 0.5,
                    "bm25_top_k": 5,
                    "bm25_skip_top_n": 0,
                    "processed_dir": str(tmp_path / "proc"),
                },
                "preprocessing": {
                    "use_word_segmentation": False,
                    "lowercase": False,
                    "prefix": "",
                    "tokenizer_backend": "auto",
                },
                "model": {
                    "backbone_name": "bkai-foundation-models/vietnamese-bi-encoder",
                    "max_seq_length": 128,
                    "output_dir": str(tmp_path / "model"),
                    "best_model_dir": str(best_dir),
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 8,
                    "mini_batch_size": 4,
                    "learning_rate": 2e-5,
                    "warmup_ratio": 0.1,
                    "weight_decay": 0.01,
                    "bf16": False,
                    "fp16": False,
                    "eval_steps": 10,
                    "save_total_limit": 1,
                },
                "evaluation": {
                    "batch_size": 8,
                    "threshold_path": str(thr_file),
                    "reports_dir": str(tmp_path / "reports"),
                    "retrieval_ks": [1],
                    "error_sample_size": 5,
                },
                "indexing": {"index_dir": str(idx_dir), "default_top_k": 5},
            }
        ),
        encoding="utf-8",
    )

    loaded = DuplicateDetector.from_config(cfg_path, load_index=True)
    assert loaded.threshold == pytest.approx(0.72)
    assert loaded.index.ntotal == 1

    empty_loaded = DuplicateDetector.from_config(cfg_path, load_index=False)
    assert empty_loaded.index.ntotal == 0
    assert empty_loaded.index.dim == 16


def test_check_pair_identical_clean_short_circuits_without_calling_encoder() -> None:
    detector = _make_detector(threshold=0.7)
    calls_before = detector.encoder.encode_calls  # type: ignore[attr-defined]
    res = detector.check_pair("Học Python ở đâu?", "  Học   Python ở đâu?\u200b ")
    assert res.similarity_score == pytest.approx(1.0)
    assert res.is_duplicate is True
    assert detector.encoder.encode_calls == calls_before  # type: ignore[attr-defined]


def test_duplicate_detector_with_cross_encoder_check_pair_and_rerank() -> None:
    prep = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    enc = FakeEncoder(dim=16)
    idx = FaissIndex(dim=16)
    seed_questions = [
        "Học lập trình Python ở đâu?",
        "Không được học lập trình Python ở đâu?",
    ]
    idx.add(
        enc.encode(prep.process_batch(seed_questions), normalize_embeddings=True),
        [{"raw_text": q, "processed_text": q} for q in seed_questions],
    )
    ce = FakeCrossEncoder(threshold=0.55)
    detector = DuplicateDetector(
        preprocessor=prep,
        encoder=enc,
        index=idx,
        threshold=0.9,
        cross_encoder=ce,
        candidate_k=25,
    )
    assert detector.threshold == pytest.approx(0.55)

    r_ab = detector.check_pair("Học lập trình Python ở đâu?", "Học Python ở đâu?")
    r_ba = detector.check_pair("Học Python ở đâu?", "Học lập trình Python ở đâu?")
    assert r_ab.similarity_score == pytest.approx(r_ba.similarity_score)
    assert ce.predict_calls == 2

    neg = detector.check_pair(
        "Học lập trình Python ở đâu?",
        "Không học lập trình Python ở đâu?",
    )
    assert neg.is_duplicate is False

    ranked = detector.search_duplicates("Học lập trình Python ở đâu?", top_k=2)
    assert ranked[0].raw_text == "Học lập trình Python ở đâu?"
    assert ranked[0].score > ranked[1].score


def test_duplicate_detector_from_config_fails_fast_on_missing_cross_encoder(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import sys
    import types

    class _FakeST(FakeEncoder):
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            super().__init__(dim=16)
            self.max_seq_length = 128

        def get_sentence_embedding_dimension(self) -> int:
            return self.dim

    fake_st_mod = types.ModuleType("sentence_transformers")
    fake_st_mod.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_mod)

    monkeypatch.setenv("VIQP_CROSS_ENCODER", str(tmp_path / "missing_ce"))
    with pytest.raises(FileNotFoundError, match="Cross-encoder"):
        DuplicateDetector.from_config("configs/train_config.yaml", load_index=False)
