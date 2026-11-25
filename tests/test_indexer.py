from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.indexer import FaissIndex, build_index_from_corpus
from tests.conftest import FakeEncoder


def _normalized_vecs(vecs: list[list[float]]) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0.0, 1.0, norms)


def test_faiss_index_add_and_search_returns_descending_cosine_scores() -> None:
    index = FaissIndex(dim=3)
    embs = _normalized_vecs([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.8, 0.6, 0.0]])
    items = [
        {"raw_text": "Câu hỏi A", "cluster_id": 0},
        {"raw_text": "Câu hỏi B", "cluster_id": 1},
        {"raw_text": "Câu hỏi C", "cluster_id": 0},
    ]

    assigned_ids = index.add(embs, items)
    assert assigned_ids == [0, 1, 2]
    assert index.ntotal == 3

    query = _normalized_vecs([[0.75, 0.66, 0.0]])[0]
    results = index.search(query, top_k=2)

    assert len(results) == 2
    assert results[0]["raw_text"] == "Câu hỏi C"
    assert results[1]["raw_text"] == "Câu hỏi A"
    assert results[0]["score"] >= results[1]["score"]


def test_faiss_index_handles_empty_index_and_top_k_larger_than_ntotal() -> None:
    index = FaissIndex(dim=3)
    assert index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=5) == []

    index.add(_normalized_vecs([[1.0, 0.0, 0.0]]), [{"raw_text": "Duy nhất"}])
    results = index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=10)
    assert len(results) == 1
    assert results[0]["raw_text"] == "Duy nhất"
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_faiss_index_save_and_load_preserves_vectors_and_metadata(tmp_path: Path) -> None:
    index = FaissIndex(dim=4)
    embs = _normalized_vecs([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    items = [
        {"question_id": 10, "raw_text": "Học Python ở đâu?"},
        {"question_id": 20, "raw_text": "Nấu phở bò thế nào?"},
    ]
    index.add(embs, items)

    save_dir = tmp_path / "faiss_idx"
    index.save(save_dir)

    loaded = FaissIndex.load(save_dir)
    assert loaded.dim == 4
    assert loaded.ntotal == 2

    results = loaded.search(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), top_k=1)
    assert results[0]["question_id"] == 20
    assert results[0]["raw_text"] == "Nấu phở bò thế nào?"


def test_faiss_index_validation_errors(tmp_path: Path) -> None:
    index = FaissIndex(dim=3)

    with pytest.raises(ValueError, match="dim"):
        FaissIndex(dim=0)

    with pytest.raises(ValueError, match="2D"):
        index.add(np.array([1.0, 0.0, 0.0], dtype=np.float32), [{"raw_text": "bad"}])

    with pytest.raises(ValueError, match="dimension"):
        index.add(np.ones((1, 4), dtype=np.float32), [{"raw_text": "bad"}])

    with pytest.raises(ValueError, match="equal"):
        index.add(np.ones((2, 3), dtype=np.float32), [{"raw_text": "only one"}])

    with pytest.raises(ValueError, match="top_k"):
        index.search(np.ones(3, dtype=np.float32), top_k=0)

    with pytest.raises(FileNotFoundError):
        FaissIndex.load(tmp_path / "missing_dir")


def test_build_index_from_corpus_encodes_and_indexes_questions() -> None:
    import pandas as pd

    corpus_df = pd.DataFrame(
        {
            "question_id": [0, 1],
            "raw_text": ["Học Python ở đâu?", "Nấu phở bò thế nào?"],
            "processed_text": ["Học Python ở đâu?", "Nấu phở bò thế nào?"],
            "cluster_id": [10, 20],
            "split": ["train", "test"],
        }
    )
    index = build_index_from_corpus(corpus_df, encoder=FakeEncoder(dim=16), batch_size=8)
    assert index.dim == 16
    assert index.ntotal == 2

    with pytest.raises(ValueError, match="empty corpus"):
        build_index_from_corpus(corpus_df.iloc[0:0], encoder=FakeEncoder(dim=16))


def test_faiss_index_empty_add_and_bad_query_dim() -> None:
    index = FaissIndex(dim=3)
    assert index.add(np.empty((0, 3), dtype=np.float32), []) == []

    index.add(_normalized_vecs([[1.0, 0.0, 0.0]]), [{"raw_text": "ok"}])
    with pytest.raises(ValueError, match="dimension"):
        index.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1)


def test_faiss_index_search_preserves_real_id_and_score_over_metadata_keys() -> None:
    index = FaissIndex(dim=3)
    index.add(
        _normalized_vecs([[1.0, 0.0, 0.0]]),
        [{"id": 999, "score": -123.0, "raw_text": "Câu hỏi có metadata trùng khóa"}],
    )
    results = index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=1)
    assert results[0]["id"] == 0
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_run_indexer_raises_when_best_model_missing_without_fallback(tmp_path: Path) -> None:
    import pandas as pd
    import yaml

    from src.indexer import run_indexer

    proc_dir = tmp_path / "proc"
    proc_dir.mkdir()
    pd.DataFrame(
        {
            "question_id": [0],
            "raw_text": ["Hỏi?"],
            "processed_text": ["Hỏi?"],
            "cluster_id": [0],
            "split": ["train"],
        }
    ).to_parquet(proc_dir / "corpus.parquet", index=False)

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
                    "processed_dir": str(proc_dir),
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
                    "best_model_dir": str(tmp_path / "missing_best"),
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
                    "threshold_path": str(tmp_path / "thr.json"),
                    "reports_dir": str(tmp_path / "reports"),
                    "retrieval_ks": [1],
                    "error_sample_size": 5,
                },
                "indexing": {"index_dir": str(tmp_path / "idx"), "default_top_k": 5},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="Trained model directory not found"):
        run_indexer(cfg_path, use_backbone_fallback=False)
