from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    _render_comparison_markdown,
    _render_single_eval_markdown,
    compute_pairwise_cosine_scores,
    compute_pairwise_metrics,
    compute_retrieval_metrics,
    evaluate_with_encoder,
    extract_error_samples,
    find_best_threshold,
    save_threshold,
)
from tests.conftest import FakeEncoder


def test_find_best_threshold_maximizes_f1_on_separable_scores() -> None:
    scores = np.array([0.92, 0.85, 0.78, 0.45, 0.30, 0.12], dtype=np.float32)
    labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)

    threshold, best_f1 = find_best_threshold(scores, labels)

    assert 0.45 < threshold <= 0.78
    assert best_f1 == pytest.approx(1.0)


def test_compute_pairwise_metrics_computes_exact_classification_and_auc() -> None:
    scores = np.array([0.9, 0.8, 0.4, 0.6, 0.2, 0.1], dtype=np.float32)
    labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)

    metrics = compute_pairwise_metrics(scores, labels, threshold=0.5)

    # TP=2 (0.9,0.8), FN=1 (0.4), FP=1 (0.6), TN=2 (0.2,0.1)
    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(2 / 3)
    assert metrics.f1 == pytest.approx(2 / 3)
    assert metrics.accuracy == pytest.approx(4 / 6)
    assert metrics.roc_auc > 0.8
    assert metrics.pr_auc > 0.8


def test_compute_pairwise_cosine_scores_deduplicates_unique_questions() -> None:
    encoder = FakeEncoder(dim=16)
    q1 = ["học python", "học python", "nấu phở bò"]
    q2 = ["học python cơ bản", "nấu phở bò", "học python"]

    scores = compute_pairwise_cosine_scores(encoder, q1, q2, batch_size=8)

    assert scores.shape == (3,)
    assert scores[0] > scores[1]
    assert scores[1] == pytest.approx(scores[2], abs=1e-6)
    # Encoded unique questions in a single batch call
    assert encoder.encode_calls == 1


def test_compute_retrieval_metrics_calculates_recall_at_k_and_mrr() -> None:
    # 4 items in 2 clusters: (0,1) in cluster 10; (2,3) in cluster 20
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.8, 0.2],
        ],
        dtype=np.float32,
    )
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    clusters = np.array([10, 10, 20, 20], dtype=np.int64)

    metrics = compute_retrieval_metrics(embs, clusters, ks=[1, 2])

    assert metrics["recall@1"] == pytest.approx(1.0)
    assert metrics["recall@2"] == pytest.approx(1.0)
    assert metrics["mrr@10"] == pytest.approx(1.0)


def test_compute_retrieval_metrics_handles_imperfect_ranking() -> None:
    # Query 0 (cluster 1) has its true match (item 2) at rank 2 behind distractor (item 1)
    embs = np.array(
        [
            [1.0, 0.0, 0.0],  # q0 (cluster 1)
            [0.95, 0.31, 0.0],  # distractor (cluster 2) - closest to q0
            [0.70, 0.0, 0.71],  # true match (cluster 1) - 2nd closest to q0
        ],
        dtype=np.float32,
    )
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    clusters = np.array([1, 2, 1], dtype=np.int64)

    metrics = compute_retrieval_metrics(embs, clusters, ks=[1, 2])

    # q0: rank 2 -> R@1=0, R@2=1, RR=0.5
    # q2: closest is q0 (cluster 1) -> R@1=1, R@2=1, RR=1.0
    assert metrics["recall@1"] == pytest.approx(0.5)
    assert metrics["recall@2"] == pytest.approx(1.0)
    assert metrics["mrr@10"] == pytest.approx(0.75)


def test_extract_error_samples_collects_worst_fp_and_fn() -> None:
    df = pd.DataFrame(
        {
            "raw_question1": ["q1", "q2", "q3", "q4"],
            "raw_question2": ["p1", "p2", "p3", "p4"],
            "label": [0, 0, 1, 1],
            "pair_type": ["hard_bm25", "random", "positive", "positive"],
        }
    )
    scores = np.array([0.85, 0.20, 0.30, 0.95], dtype=np.float32)

    errors = extract_error_samples(df, scores, threshold=0.5, limit=5)

    assert len(errors["false_positives"]) == 1
    assert errors["false_positives"][0]["raw_question1"] == "q1"
    assert len(errors["false_negatives"]) == 1
    assert errors["false_negatives"][0]["raw_question1"] == "q3"


def test_save_threshold_writes_valid_json(tmp_path: Path) -> None:
    out_file = tmp_path / "threshold.json"
    save_threshold(out_file, threshold=0.6789, val_f1=0.9123, mode="zero-shot")

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["threshold"] == pytest.approx(0.6789)
    assert payload["val_f1"] == pytest.approx(0.9123)
    assert payload["mode"] == "zero-shot"


def test_evaluate_with_encoder_and_markdown_rendering() -> None:
    encoder = FakeEncoder(dim=16)
    val_df = pd.DataFrame(
        {
            "question1": ["học python", "nấu phở"],
            "question2": ["học python cơ bản", "lái xe ô tô"],
            "raw_question1": ["học python", "nấu phở"],
            "raw_question2": ["học python cơ bản", "lái xe ô tô"],
            "label": [1, 0],
            "pair_type": ["positive", "random"],
        }
    )
    test_df = val_df.copy()
    test_corpus_df = pd.DataFrame(
        {
            "processed_text": ["học python", "học python cơ bản", "nấu phở", "nấu phở bò"],
            "cluster_id": [0, 0, 1, 1],
        }
    )

    zero_shot_payload = evaluate_with_encoder(
        encoder=encoder,
        val_df=val_df,
        test_df=test_df,
        test_corpus_df=test_corpus_df,
        batch_size=8,
        retrieval_ks=[1, 2],
        error_sample_size=5,
        mode="zero-shot",
        model_path="fake-model",
    )

    assert zero_shot_payload["mode"] == "zero-shot"
    assert zero_shot_payload["test_pairwise"]["f1"] == pytest.approx(1.0)
    assert zero_shot_payload["test_retrieval"]["recall@1"] == pytest.approx(1.0)

    single_md = _render_single_eval_markdown(zero_shot_payload)
    assert "fake-model" in single_md
    assert "Validation" in single_md
    assert "Test" in single_md

    trained_payload = dict(zero_shot_payload)
    trained_payload["mode"] = "trained"
    comp_md = _render_comparison_markdown(zero_shot_payload, trained_payload)
    assert "Zero-shot" in comp_md
    assert "Fine-tuned" in comp_md


def test_evaluate_edge_cases_and_validation() -> None:
    encoder = FakeEncoder(dim=16)

    with pytest.raises(ValueError, match="equal length"):
        compute_pairwise_cosine_scores(encoder, ["a"], ["b", "c"])

    empty_scores = compute_pairwise_cosine_scores(encoder, [], [])
    assert empty_scores.size == 0

    with pytest.raises(ValueError, match="empty scores"):
        find_best_threshold([], [])

    thr, f1 = find_best_threshold([0.8, 0.9], [1, 1])
    assert thr == pytest.approx(0.5)
    assert f1 == pytest.approx(1.0)

    empty_ret = compute_retrieval_metrics(np.empty((0, 3), dtype=np.float32), [], ks=[1, 5])
    assert empty_ret == {"recall@1": 0.0, "recall@5": 0.0, "mrr@10": 0.0}

    singleton_ret = compute_retrieval_metrics(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), [0, 1], ks=[1]
    )
    assert singleton_ret == {"recall@1": 0.0, "mrr@10": 0.0}

    with pytest.raises(ValueError, match="same number of rows"):
        compute_retrieval_metrics(np.eye(2, dtype=np.float32), [0, 1, 2], ks=[1])

    empty_errs = extract_error_samples(pd.DataFrame(), np.empty(0), threshold=0.5, limit=5)
    assert empty_errs == {"false_positives": [], "false_negatives": []}


def test_run_evaluation_rejects_invalid_mode(tmp_path: Path) -> None:
    from src.evaluate import run_evaluation

    with pytest.raises(ValueError, match="zero-shot"):
        run_evaluation(tmp_path / "missing.yaml", mode="invalid")


def test_run_evaluation_trained_mode_raises_file_not_found_when_checkpoint_missing(
    tmp_path: Path,
) -> None:
    import yaml

    from src.evaluate import run_evaluation

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    empty_pairs = pd.DataFrame(
        {
            "question1": ["a", "b"],
            "question2": ["a2", "c"],
            "raw_question1": ["a", "b"],
            "raw_question2": ["a2", "c"],
            "label": [1, 0],
            "pair_type": ["positive", "random"],
        }
    )
    empty_pairs.to_parquet(proc_dir / "val_pairs.parquet", index=False)
    empty_pairs.to_parquet(proc_dir / "test_pairs.parquet", index=False)
    pd.DataFrame(
        {"processed_text": ["a", "a2", "b", "c"], "cluster_id": [0, 0, 1, 2], "split": ["test"] * 4}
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
                    "best_model_dir": str(tmp_path / "missing_best_model"),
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
                    "threshold_path": str(tmp_path / "threshold.json"),
                    "reports_dir": str(tmp_path / "reports"),
                    "retrieval_ks": [1, 5],
                    "error_sample_size": 5,
                },
                "indexing": {"index_dir": str(tmp_path / "idx"), "default_top_k": 5},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="Trained model directory not found"):
        run_evaluation(cfg_path, mode="trained")


def test_render_single_eval_markdown_falls_back_when_raw_columns_missing() -> None:
    df = pd.DataFrame(
        {
            "question1": ["câu hỏi A", "câu hỏi B"],
            "question2": ["câu hỏi C", "câu hỏi D"],
            "label": [0, 1],
        }
    )
    scores = np.array([0.9, 0.2], dtype=np.float32)
    errors = extract_error_samples(df, scores, threshold=0.5, limit=5)

    payload = {
        "mode": "zero-shot",
        "model_path": "fake-model",
        "val_pairwise": {
            "threshold": 0.5,
            "f1": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "accuracy": 0.5,
            "roc_auc": 0.5,
            "pr_auc": 0.5,
        },
        "test_pairwise": {
            "threshold": 0.5,
            "f1": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "accuracy": 0.5,
            "roc_auc": 0.5,
            "pr_auc": 0.5,
        },
        "test_retrieval": {"recall@1": 0.5, "mrr@10": 0.5},
        "errors": errors,
    }
    md = _render_single_eval_markdown(payload)
    assert "câu hỏi A" in md
    assert "câu hỏi B" in md


def test_compute_retrieval_metrics_chunked_matches_exact_ranking() -> None:
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.95, 0.31, 0.0],
            [0.70, 0.0, 0.71],
            [0.0, 1.0, 0.0],
            [0.0, 0.9, 0.43],
        ],
        dtype=np.float32,
    )
    clusters = np.array([1, 2, 1, 3, 3], dtype=np.int64)

    full = compute_retrieval_metrics(embs, clusters, ks=[1, 2])
    chunked = compute_retrieval_metrics(embs, clusters, ks=[1, 2], batch_size=2)

    assert chunked["recall@1"] == pytest.approx(full["recall@1"])
    assert chunked["recall@2"] == pytest.approx(full["recall@2"])
    assert chunked["mrr@10"] == pytest.approx(full["mrr@10"])
