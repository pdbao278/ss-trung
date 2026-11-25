from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import load_config


class EncoderProtocol(Protocol):
    """Minimal interface shared by SentenceTransformer and test FakeEncoder."""

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class PairwiseMetrics:
    """Pairwise duplicate classification metrics."""

    threshold: float
    f1: float
    precision: float
    recall: float
    accuracy: float
    roc_auc: float
    pr_auc: float
    num_pairs: int
    num_positives: int
    num_negatives: int


def compute_pairwise_cosine_scores(
    encoder: EncoderProtocol,
    questions_1: Sequence[str],
    questions_2: Sequence[str],
    batch_size: int = 64,
) -> np.ndarray:
    """Compute cosine similarity for question pairs by encoding unique questions once."""
    if len(questions_1) != len(questions_2):
        raise ValueError(
            f"questions_1 ({len(questions_1)}) and questions_2 ({len(questions_2)}) "
            "must have equal length."
        )
    if not questions_1:
        return np.empty(0, dtype=np.float32)

    unique_texts = list(dict.fromkeys([*questions_1, *questions_2]))
    embeddings = np.asarray(
        encoder.encode(
            unique_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    embeddings = embeddings / norms

    index_map = {text: idx for idx, text in enumerate(unique_texts)}
    idx_1 = np.fromiter((index_map[q] for q in questions_1), dtype=np.int64, count=len(questions_1))
    idx_2 = np.fromiter((index_map[q] for q in questions_2), dtype=np.int64, count=len(questions_2))

    return np.sum(embeddings[idx_1] * embeddings[idx_2], axis=1).astype(np.float32)


def find_best_threshold(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> tuple[float, float]:
    """Find the cosine similarity threshold that maximizes F1 score on validation data."""
    y_score = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.int64)
    if y_score.size == 0:
        raise ValueError("Cannot find threshold on empty scores.")
    if np.unique(y_true).size < 2:
        return 0.5, float(f1_score(y_true, (y_score >= 0.5).astype(np.int64), zero_division=0))

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    if thresholds.size == 0:
        return 0.5, float(f1_score(y_true, (y_score >= 0.5).astype(np.int64), zero_division=0))

    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0.0, (2.0 * p * r) / np.where(denom > 0.0, denom, 1.0), 0.0)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def compute_pairwise_metrics(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    threshold: float,
) -> PairwiseMetrics:
    """Compute F1, Precision, Recall, Accuracy, ROC-AUC, and PR-AUC at a fixed threshold."""
    y_score = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = (y_score >= threshold).astype(np.int64)

    has_both_classes = np.unique(y_true).size >= 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both_classes else 0.0

    num_pos = int(np.sum(y_true == 1))
    num_neg = int(np.sum(y_true == 0))

    return PairwiseMetrics(
        threshold=float(threshold),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        num_pairs=int(y_true.size),
        num_positives=num_pos,
        num_negatives=num_neg,
    )


def compute_retrieval_metrics(
    embeddings: np.ndarray,
    cluster_ids: Sequence[int] | np.ndarray,
    ks: Sequence[int] = (1, 5, 10),
    batch_size: int = 512,
) -> dict[str, float]:
    """Compute Recall@K (any same-cluster hit in top-K) and MRR@10 for duplicate retrieval."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    embs = np.asarray(embeddings, dtype=np.float32)
    clusters = np.asarray(cluster_ids, dtype=np.int64)
    if embs.ndim != 2 or embs.shape[0] != clusters.shape[0]:
        raise ValueError(
            f"embeddings ({embs.shape}) and cluster_ids ({clusters.shape}) "
            "must have the same number of rows."
        )
    n = embs.shape[0]
    if n == 0:
        metrics = {f"recall@{k}": 0.0 for k in ks}
        metrics["mrr@10"] = 0.0
        return metrics

    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    embs = embs / norms

    max_k = min(max([*ks, 10]), max(n - 1, 1))
    unique_clusters, counts = np.unique(clusters, return_counts=True)
    cluster_counts = dict(zip(unique_clusters.tolist(), counts.tolist(), strict=True))

    recall_hits = {k: 0 for k in ks}
    mrr_sum = 0.0
    valid_queries = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sim_chunk = embs[start:end] @ embs.T
        row_offsets = np.arange(end - start)
        col_indices = np.arange(start, end)
        sim_chunk[row_offsets, col_indices] = -np.inf

        if max_k < n:
            part_idx = np.argpartition(-sim_chunk, max_k - 1, axis=1)[:, :max_k]
            part_scores = np.take_along_axis(sim_chunk, part_idx, axis=1)
            order = np.argsort(-part_scores, axis=1)
            top_indices = np.take_along_axis(part_idx, order, axis=1)
        else:
            top_indices = np.argsort(-sim_chunk, axis=1)[:, :max_k]

        for local_idx, row_idx in enumerate(range(start, end)):
            c_id = int(clusters[row_idx])
            if cluster_counts[c_id] < 2:
                continue
            valid_queries += 1
            ranked_clusters = clusters[top_indices[local_idx]]
            matches = ranked_clusters == c_id

            for k in ks:
                if np.any(matches[: min(k, max_k)]):
                    recall_hits[k] += 1

            top_10_matches = matches[: min(10, max_k)]
            if np.any(top_10_matches):
                first_rank = int(np.argmax(top_10_matches)) + 1
                mrr_sum += 1.0 / first_rank

    if valid_queries == 0:
        metrics = {f"recall@{k}": 0.0 for k in ks}
        metrics["mrr@10"] = 0.0
        return metrics

    metrics = {f"recall@{k}": recall_hits[k] / valid_queries for k in ks}
    metrics["mrr@10"] = mrr_sum / valid_queries
    return metrics


def extract_error_samples(
    pairs_df: pd.DataFrame,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
    limit: int = 20,
) -> dict[str, list[dict[str, object]]]:
    """Extract highest-confidence false positives and lowest-confidence false negatives."""
    if limit <= 0 or pairs_df.empty:
        return {"false_positives": [], "false_negatives": []}

    work = pairs_df.copy()
    work["score"] = np.asarray(scores, dtype=np.float64)

    fp_df = work[(work["label"] == 0) & (work["score"] >= threshold)].sort_values(
        "score", ascending=False
    )
    fn_df = work[(work["label"] == 1) & (work["score"] < threshold)].sort_values(
        "score", ascending=True
    )

    cols = [
        c
        for c in (
            "raw_question1",
            "raw_question2",
            "question1",
            "question2",
            "pair_type",
            "label",
            "score",
        )
        if c in work.columns
    ]
    return {
        "false_positives": fp_df[cols].head(limit).to_dict(orient="records"),
        "false_negatives": fn_df[cols].head(limit).to_dict(orient="records"),
    }


def save_threshold(
    path: str | Path,
    threshold: float,
    val_f1: float,
    mode: str,
) -> None:
    """Save the selected validation decision threshold as JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "threshold": float(threshold),
        "val_f1": float(val_f1),
        "mode": mode,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _render_single_eval_markdown(payload: dict[str, object]) -> str:
    mode = payload["mode"]
    model_path = payload["model_path"]
    val_m = payload["val_pairwise"]
    test_m = payload["test_pairwise"]
    ret_m = payload["test_retrieval"]
    assert isinstance(val_m, dict)
    assert isinstance(test_m, dict)
    assert isinstance(ret_m, dict)

    lines = [
        f"# Báo cáo Đánh giá Mô hình ({mode})",
        f"- **Model:** `{model_path}`",
        f"- **Ngưỡng tối ưu (chọn trên Val):** `{val_m['threshold']:.4f}`",
        "",
        "## 1. Phân loại cặp (Pairwise Classification)",
        "",
        "| Split | F1 | Precision | Recall | Accuracy | ROC-AUC | PR-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Validation | {val_m['f1']:.4f} | {val_m['precision']:.4f} | {val_m['recall']:.4f} "
        f"| {val_m['accuracy']:.4f} | {val_m['roc_auc']:.4f} | {val_m['pr_auc']:.4f} |",
        f"| Test | {test_m['f1']:.4f} | {test_m['precision']:.4f} | {test_m['recall']:.4f} "
        f"| {test_m['accuracy']:.4f} | {test_m['roc_auc']:.4f} | {test_m['pr_auc']:.4f} |",
        "",
        "## 2. Truy xuất trùng lặp trên Test (Retrieval)",
        "",
        "| Chỉ số | Giá trị |",
        "| :--- | ---: |",
    ]
    for k, v in ret_m.items():
        lines.append(f"| `{k}` | {float(v):.4f} |")

    errors = payload.get("errors", {})
    if isinstance(errors, dict):
        fps = errors.get("false_positives", [])[:5]
        fns = errors.get("false_negatives", [])[:5]
        lines.extend(["", "## 3. Mẫu lỗi tiêu biểu trên Test"])
        lines.append("### False Positives (Báo trùng nhầm)")
        for item in fps:
            q1 = item.get("raw_question1") or item.get("question1", "")
            q2 = item.get("raw_question2") or item.get("question2", "")
            lines.append(f'- ({item["score"]:.3f}, `{item.get("pair_type", "")}`) "{q1}" vs "{q2}"')
        lines.append("")
        lines.append("### False Negatives (Bỏ sót trùng)")
        for item in fns:
            q1 = item.get("raw_question1") or item.get("question1", "")
            q2 = item.get("raw_question2") or item.get("question2", "")
            lines.append(f'- ({item["score"]:.3f}) "{q1}" vs "{q2}"')

    return "\n".join(lines) + "\n"


def _render_comparison_markdown(
    zero_shot: dict[str, object],
    trained: dict[str, object],
) -> str:
    z_test = zero_shot["test_pairwise"]
    t_test = trained["test_pairwise"]
    z_ret = zero_shot["test_retrieval"]
    t_ret = trained["test_retrieval"]
    assert isinstance(z_test, dict) and isinstance(t_test, dict)
    assert isinstance(z_ret, dict) and isinstance(t_ret, dict)

    lines = [
        "# Báo cáo So sánh Hiệu năng: Zero-shot vs Fine-tuned Sentence-BERT",
        "",
        "## 1. Kết quả trên tập Test (Ngưỡng chọn từ Validation)",
        "",
        "| Mô hình | Threshold | Test F1 | Precision | Recall | ROC-AUC | PR-AUC | MRR@10 | Recall@1 | Recall@5 |",  # noqa: E501
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Zero-shot (`{zero_shot['model_path']}`) | {z_test['threshold']:.4f} | "
        f"{z_test['f1']:.4f} | {z_test['precision']:.4f} | {z_test['recall']:.4f} | "
        f"{z_test['roc_auc']:.4f} | {z_test['pr_auc']:.4f} | {z_ret['mrr@10']:.4f} | "
        f"{z_ret.get('recall@1', 0.0):.4f} | {z_ret.get('recall@5', 0.0):.4f} |",
        f"| Fine-tuned (`{trained['model_path']}`) | {t_test['threshold']:.4f} | "
        f"{t_test['f1']:.4f} | {t_test['precision']:.4f} | {t_test['recall']:.4f} | "
        f"{t_test['roc_auc']:.4f} | {t_test['pr_auc']:.4f} | {t_ret['mrr@10']:.4f} | "
        f"{t_ret.get('recall@1', 0.0):.4f} | {t_ret.get('recall@5', 0.0):.4f} |",
        "",
        "## 2. Mức cải thiện (Fine-tuned - Zero-shot)",
        f"- **Test F1:** `{t_test['f1'] - z_test['f1']:+.4f}`",
        f"- **PR-AUC:** `{t_test['pr_auc'] - z_test['pr_auc']:+.4f}`",
        f"- **MRR@10:** `{t_ret['mrr@10'] - z_ret['mrr@10']:+.4f}`",
        f"- **Recall@5:** `{t_ret.get('recall@5', 0.0) - z_ret.get('recall@5', 0.0):+.4f}`",
    ]
    return "\n".join(lines) + "\n"


def evaluate_with_encoder(
    encoder: EncoderProtocol,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_corpus_df: pd.DataFrame,
    batch_size: int,
    retrieval_ks: Sequence[int],
    error_sample_size: int,
    mode: str,
    model_path: str,
) -> dict[str, object]:
    """Run full pairwise & retrieval evaluation using an already-loaded encoder."""
    val_scores = compute_pairwise_cosine_scores(
        encoder,
        val_df["question1"].tolist(),
        val_df["question2"].tolist(),
        batch_size=batch_size,
    )
    best_threshold, best_val_f1 = find_best_threshold(val_scores, val_df["label"].to_numpy())
    val_metrics = compute_pairwise_metrics(val_scores, val_df["label"].to_numpy(), best_threshold)

    test_scores = compute_pairwise_cosine_scores(
        encoder,
        test_df["question1"].tolist(),
        test_df["question2"].tolist(),
        batch_size=batch_size,
    )
    test_metrics = compute_pairwise_metrics(
        test_scores, test_df["label"].to_numpy(), best_threshold
    )

    test_corpus_texts = test_corpus_df["processed_text"].tolist()
    test_corpus_embs = np.asarray(
        encoder.encode(
            test_corpus_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    retrieval_metrics = compute_retrieval_metrics(
        test_corpus_embs,
        test_corpus_df["cluster_id"].to_numpy(),
        ks=retrieval_ks,
    )

    errors = extract_error_samples(
        test_df,
        test_scores,
        threshold=best_threshold,
        limit=error_sample_size,
    )

    return {
        "mode": mode,
        "model_path": model_path,
        "best_val_threshold": best_threshold,
        "best_val_f1": best_val_f1,
        "val_pairwise": asdict(val_metrics),
        "test_pairwise": asdict(test_metrics),
        "test_retrieval": retrieval_metrics,
        "errors": errors,
    }


def run_evaluation(config_path: str | Path, mode: str) -> dict[str, object]:
    """Load model & processed datasets, run evaluation, and save reports/thresholds."""
    import torch
    from sentence_transformers import SentenceTransformer

    if mode not in {"zero-shot", "trained"}:
        raise ValueError(f"mode must be 'zero-shot' or 'trained', got {mode!r}")

    cfg = load_config(config_path)
    processed_dir = Path(cfg.dataset.processed_dir)
    val_df = pd.read_parquet(processed_dir / "val_pairs.parquet")
    test_df = pd.read_parquet(processed_dir / "test_pairs.parquet")
    corpus_df = pd.read_parquet(processed_dir / "corpus.parquet")
    test_corpus_df = corpus_df[corpus_df["split"] == "test"].reset_index(drop=True)

    model_path = cfg.model.backbone_name if mode == "zero-shot" else cfg.model.best_model_dir
    if mode == "trained" and not Path(model_path).exists():
        raise FileNotFoundError(
            f"Trained model directory not found: {model_path}. Run training first."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_path, device=device)
    model.max_seq_length = cfg.model.max_seq_length

    payload = evaluate_with_encoder(
        encoder=model,
        val_df=val_df,
        test_df=test_df,
        test_corpus_df=test_corpus_df,
        batch_size=cfg.evaluation.batch_size,
        retrieval_ks=cfg.evaluation.retrieval_ks,
        error_sample_size=cfg.evaluation.error_sample_size,
        mode=mode,
        model_path=model_path,
    )

    reports_dir = Path(cfg.evaluation.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    slug = mode.replace("-", "_")

    (reports_dir / f"eval_{slug}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (reports_dir / f"eval_{slug}.md").write_text(
        _render_single_eval_markdown(payload),
        encoding="utf-8",
    )

    threshold_file = Path(cfg.evaluation.threshold_path)
    if mode == "trained" or not threshold_file.exists():
        save_threshold(
            threshold_file,
            threshold=float(payload["best_val_threshold"]),
            val_f1=float(payload["best_val_f1"]),
            mode=mode,
        )

    zero_shot_json = reports_dir / "eval_zero_shot.json"
    trained_json = reports_dir / "eval_trained.json"
    if zero_shot_json.is_file() and trained_json.is_file():
        zero_shot_data = json.loads(zero_shot_json.read_text(encoding="utf-8"))
        trained_data = json.loads(trained_json.read_text(encoding="utf-8"))
        (reports_dir / "evaluation_report.md").write_text(
            _render_comparison_markdown(zero_shot_data, trained_data),
            encoding="utf-8",
        )

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SBERT duplicate question detector.")
    parser.add_argument(
        "--config",
        default="configs/train_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--mode",
        choices=["zero-shot", "trained"],
        default="zero-shot",
        help="Evaluation mode: zero-shot backbone or trained checkpoint.",
    )
    args = parser.parse_args()
    payload = run_evaluation(args.config, args.mode)
    test_m = payload["test_pairwise"]
    ret_m = payload["test_retrieval"]
    assert isinstance(test_m, dict) and isinstance(ret_m, dict)
    print(
        f"[{args.mode}] Test F1={test_m['f1']:.4f}, PR-AUC={test_m['pr_auc']:.4f}, "
        f"ROC-AUC={test_m['roc_auc']:.4f}, MRR@10={ret_m['mrr@10']:.4f}, "
        f"Recall@1={ret_m.get('recall@1', 0.0):.4f}, Recall@5={ret_m.get('recall@5', 0.0):.4f}"
    )


if __name__ == "__main__":
    main()
