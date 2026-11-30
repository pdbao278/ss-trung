from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.chat_dataset import (
    PairExample,
    load_chat_pairs_jsonl,
    load_standard_hard_pairs,
    load_standard_logic_examples,
    load_viepaws_datasets,
    load_vilexnorm_split,
)
from src.config import CrossEncoderAppConfig, load_config, load_cross_encoder_config
from src.cross_encoder import PhoBERTCrossEncoder
from src.evaluate import compute_pairwise_cosine_scores
from src.preprocessing import TextPreprocessor


class CrossEncoderPredictorProtocol(Protocol):
    """Minimal prediction interface shared by PhoBERTCrossEncoder and FakeCrossEncoder."""

    threshold: float
    temperature: float
    model_name: str

    def predict(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> np.ndarray: ...


@dataclass(frozen=True)
class ClassificationMetrics:
    """Binary classification metrics including FPR and confusion counts."""

    threshold: float
    f1: float
    precision: float
    recall: float
    accuracy: float
    fpr: float
    roc_auc: float
    pr_auc: float
    tp: int
    fp: int
    tn: int
    fn: int
    num_pairs: int
    num_positives: int
    num_negatives: int


def find_best_threshold_f1(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> tuple[float, float]:
    """Find threshold maximizing F1; on F1 ties, prefer the higher threshold."""
    y_score = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.int64)
    if y_score.size == 0 or y_score.size != y_true.size:
        raise ValueError("scores and labels must be non-empty and have equal length.")
    if np.unique(y_true).size < 2:
        f1 = float(f1_score(y_true, (y_score >= 0.5).astype(np.int64), zero_division=0))
        return 0.5, f1

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    if thresholds.size == 0:
        f1 = float(f1_score(y_true, (y_score >= 0.5).astype(np.int64), zero_division=0))
        return 0.5, f1

    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0.0, (2.0 * p * r) / np.where(denom > 0.0, denom, 1.0), 0.0)
    max_f1 = float(np.max(f1s))
    tied_indices = np.flatnonzero(np.isclose(f1s, max_f1, atol=1e-12, rtol=0.0))
    best_threshold = float(np.max(thresholds[tied_indices]))
    return best_threshold, max_f1


def find_best_threshold_stage2(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    max_fpr: float = 0.10,
) -> tuple[float, ClassificationMetrics]:
    """Select threshold satisfying FPR <= max_fpr while maximizing Recall, then F1."""
    y_score = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.int64)
    if y_score.size == 0 or y_score.size != y_true.size:
        raise ValueError("scores and labels must be non-empty and have equal length.")

    candidates = np.unique(y_score)
    feasible: list[tuple[tuple[float, float, float], float, ClassificationMetrics]] = []
    fallback: list[tuple[tuple[float, float, float], float, ClassificationMetrics]] = []

    for thr in candidates.tolist():
        metrics = compute_classification_metrics(y_score, y_true, float(thr))
        if metrics.fpr <= max_fpr + 1e-12:
            feasible.append(((metrics.recall, metrics.f1, float(thr)), float(thr), metrics))
        else:
            fallback.append(((-metrics.fpr, metrics.recall, metrics.f1), float(thr), metrics))

    if feasible:
        _, best_thr, best_metrics = max(feasible, key=lambda item: item[0])
        return best_thr, best_metrics

    _, best_thr, best_metrics = max(fallback, key=lambda item: item[0])
    return best_thr, best_metrics


def compute_classification_metrics(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    threshold: float,
) -> ClassificationMetrics:
    """Compute pairwise classification metrics and FPR at a fixed threshold."""
    y_score = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = (y_score >= threshold).astype(np.int64)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    neg_total = fp + tn
    fpr = float(fp / neg_total) if neg_total > 0 else 0.0
    has_both = np.unique(y_true).size >= 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else 0.0
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both else 0.0

    return ClassificationMetrics(
        threshold=float(threshold),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        fpr=fpr,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        num_pairs=int(y_true.size),
        num_positives=tp + fn,
        num_negatives=neg_total,
    )


def _score_pair_examples(
    predictor: CrossEncoderPredictorProtocol,
    items: Sequence[PairExample],
    batch_size: int,
) -> np.ndarray:
    if not items:
        return np.empty(0, dtype=np.float32)
    raw_pairs = [(item.raw_sentence1, item.raw_sentence2) for item in items]
    return np.asarray(predictor.predict(raw_pairs, batch_size=batch_size), dtype=np.float32)


def evaluate_grouped_pairs(
    items: Sequence[PairExample],
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute overall metrics and per-category breakdown for PairExample items."""
    labels = np.asarray([item.label for item in items], dtype=np.int64)
    overall = asdict(compute_classification_metrics(scores, labels, threshold))

    categories = sorted({item.category or "unknown" for item in items})
    by_category: dict[str, dict[str, Any]] = {}
    for cat in categories:
        mask = np.asarray([(item.category or "unknown") == cat for item in items], dtype=bool)
        by_category[cat] = asdict(
            compute_classification_metrics(scores[mask], labels[mask], threshold)
        )
    return {"overall": overall, "by_category": by_category}


def _example_rows(
    items: Sequence[PairExample],
    scores: np.ndarray,
    threshold: float,
    sbert_scores: np.ndarray | None = None,
    sbert_threshold: float | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        score = float(scores[idx])
        row: dict[str, Any] = {
            "category": item.category,
            "sentence1": item.raw_sentence1,
            "sentence2": item.raw_sentence2,
            "label": item.label,
            "score": score,
            "pred": int(score >= threshold),
        }
        if sbert_scores is not None and sbert_threshold is not None:
            sb_score = float(sbert_scores[idx])
            row["sbert_score"] = sb_score
            row["sbert_pred"] = int(sb_score >= sbert_threshold)
        rows.append(row)
    return rows


def _optional_sbert_baseline(
    sbert_config_path: str | Path | None,
    hard_test: Sequence[PairExample],
    logic_examples: Sequence[PairExample],
    viepaws_test: Sequence[PairExample],
) -> dict[str, Any] | None:
    if sbert_config_path is None:
        return None
    cfg_file = Path(sbert_config_path)
    if not cfg_file.is_file():
        return None

    sbert_cfg = load_config(cfg_file)
    best_dir = Path(sbert_cfg.model.best_model_dir)
    thr_file = Path(sbert_cfg.evaluation.threshold_path)
    if not best_dir.is_dir() or not thr_file.is_file():
        return None

    import torch
    from sentence_transformers import SentenceTransformer

    sbert_prep = TextPreprocessor.from_config(sbert_cfg.preprocessing)
    thr_data = json.loads(thr_file.read_text(encoding="utf-8"))
    sbert_thr = float(thr_data["threshold"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(str(best_dir), device=device)
    encoder.max_seq_length = sbert_cfg.model.max_seq_length

    def _score_items(items: Sequence[PairExample]) -> np.ndarray:
        q1 = sbert_prep.process_batch([item.raw_sentence1 for item in items])
        q2 = sbert_prep.process_batch([item.raw_sentence2 for item in items])
        return compute_pairwise_cosine_scores(
            encoder, q1, q2, batch_size=sbert_cfg.evaluation.batch_size
        )

    vp_scores = _score_items(viepaws_test)
    unseen_mask = np.asarray([item.is_unseen for item in viepaws_test], dtype=bool)
    vp_labels = np.asarray([item.label for item in viepaws_test], dtype=np.int64)
    hard_scores = _score_items(hard_test)
    logic_scores = _score_items(logic_examples)

    return {
        "model_path": str(best_dir),
        "threshold": sbert_thr,
        "test_viepaws_all": asdict(compute_classification_metrics(vp_scores, vp_labels, sbert_thr)),
        "test_viepaws_unseen": asdict(
            compute_classification_metrics(
                vp_scores[unseen_mask], vp_labels[unseen_mask], sbert_thr
            )
        ),
        "hard_pairs_test": evaluate_grouped_pairs(hard_test, hard_scores, sbert_thr),
        "logic_scores": logic_scores,
    }


def _render_stage1_dev_md(payload: dict[str, Any]) -> str:
    dv = payload["dev_viepaws"]
    lines = [
        "# Báo cáo Đánh giá Cross-Encoder Giai đoạn 1 (Dev)",
        "",
        f"- **Model:** `{payload['model_name']}`",
        f"- **Temperature:** `{payload['temperature']:.4f}`",
        f"- **Ngưỡng (chọn trên dev ViePAWS):** `{payload['threshold']:.4f}`",
        "",
        "## 1. ViePAWS Dev",
        "",
        "| Số cặp | F1 | Precision | Recall | Accuracy | FPR | ROC-AUC | PR-AUC |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {dv['num_pairs']} | {dv['f1']:.4f} | {dv['precision']:.4f} | {dv['recall']:.4f} "
        f"| {dv['accuracy']:.4f} | {dv['fpr']:.4f} | {dv['roc_auc']:.4f} | {dv['pr_auc']:.4f} |",
        "",
    ]
    hv = payload.get("hard_pairs_val", {}).get("overall")
    if isinstance(hv, dict):
        lines.extend(
            [
                "## 2. Cặp khó chuẩn (Validation)",
                "",
                f"- F1={hv['f1']:.4f}, Recall={hv['recall']:.4f}, FPR={hv['fpr']:.4f} "
                f"({hv['fp']}/{hv['num_negatives']} báo trùng nhầm)",
                "",
            ]
        )
    return "\n".join(lines)


def _render_stage1_test_md(payload: dict[str, Any]) -> str:
    all_m = payload["test_viepaws_all"]
    unseen_m = payload["test_viepaws_unseen"]
    hard_overall = payload["hard_pairs_test"]["overall"]
    hard_cats = payload["hard_pairs_test"]["by_category"]
    sbert = payload.get("sbert_baseline")

    lines = [
        "# Báo cáo Đánh giá Cross-Encoder Giai đoạn 1 (Test — Văn phong chuẩn)",
        "",
        f"- **Model:** `{payload['model_name']}`",
        f"- **Temperature (khóa từ dev):** `{payload['temperature']:.4f}`",
        f"- **Ngưỡng (khóa từ dev):** `{payload['threshold']:.4f}`",
        "",
        "## 1. ViePAWS Test",
        "",
        "| Tập | Số cặp | F1 | Precision | Recall | Accuracy | FPR | ROC-AUC | PR-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Toàn bộ Test | {all_m['num_pairs']} | {all_m['f1']:.4f} | {all_m['precision']:.4f} "
        f"| {all_m['recall']:.4f} | {all_m['accuracy']:.4f} | {all_m['fpr']:.4f} "
        f"| {all_m['roc_auc']:.4f} | {all_m['pr_auc']:.4f} |",
        f"| Unseen (cả 2 vế mới) | {unseen_m['num_pairs']} | {unseen_m['f1']:.4f} "
        f"| {unseen_m['precision']:.4f} | {unseen_m['recall']:.4f} | {unseen_m['accuracy']:.4f} "
        f"| {unseen_m['fpr']:.4f} | {unseen_m['roc_auc']:.4f} | {unseen_m['pr_auc']:.4f} |",
    ]

    if isinstance(sbert, dict):
        sa = sbert["test_viepaws_all"]
        su = sbert["test_viepaws_unseen"]
        lines.append(
            f"| Baseline SBERT (Toàn bộ, τ={sbert['threshold']:.4f}) | {sa['num_pairs']} "
            f"| {sa['f1']:.4f} | {sa['precision']:.4f} | {sa['recall']:.4f} "
            f"| {sa['accuracy']:.4f} | {sa['fpr']:.4f} | {sa['roc_auc']:.4f} | {sa['pr_auc']:.4f} |"
        )
        lines.append(
            f"| Baseline SBERT (Unseen) | {su['num_pairs']} | {su['f1']:.4f} "
            f"| {su['precision']:.4f} | {su['recall']:.4f} | {su['accuracy']:.4f} "
            f"| {su['fpr']:.4f} | {su['roc_auc']:.4f} | {su['pr_auc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Cặp khó viết chuẩn (`data/hard_pairs.json` — test)",
            "",
            "| Nhóm | Báo trùng nhầm (FP) | Tìm đúng trùng (TP) | F1 | FPR |",
            "| :--- | ---: | ---: | ---: | ---: |",
            f"| Tất cả | {hard_overall['fp']}/{hard_overall['num_negatives']} "
            f"| {hard_overall['tp']}/{hard_overall['num_positives']} "
            f"| {hard_overall['f1']:.4f} | {hard_overall['fpr']:.4f} |",
        ]
    )
    for cat, m in hard_cats.items():
        lines.append(
            f"| {cat} | {m['fp']}/{m['num_negatives']} | {m['tp']}/{m['num_positives']} "
            f"| {m['f1']:.4f} | {m['fpr']:.4f} |"
        )

    if isinstance(sbert, dict):
        sh = sbert["hard_pairs_test"]["overall"]
        lines.append(
            f"| Baseline SBERT (Tất cả) | {sh['fp']}/{sh['num_negatives']} "
            f"| {sh['tp']}/{sh['num_positives']} | {sh['f1']:.4f} | {sh['fpr']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Bản viết chuẩn của bảng ví dụ bẫy logic",
            "",
            "| Nhóm | Câu 1 | Câu 2 | Nhãn | Điểm Cross-Encoder | Dự đoán |",
            "| :--- | :--- | :--- | :---: | ---: | :---: |",
        ]
    )
    for row in payload["standard_logic_examples"]:
        lbl = "Trùng" if row["label"] == 1 else "Khác"
        pred = "Trùng" if row["pred"] == 1 else "Khác"
        lines.append(
            f"| {row['category']} | {row['sentence1']} | {row['sentence2']} "
            f"| {lbl} | {row['score']:.4f} | {pred} |"
        )

    return "\n".join(lines) + "\n"


def evaluate_stage1_dev(
    cross_encoder: CrossEncoderPredictorProtocol,
    cfg: CrossEncoderAppConfig,
    *,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Evaluate a Stage 1 cross-encoder on ViePAWS dev and standard hard pairs."""
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    viepaws = load_viepaws_datasets(cfg.data.viepaws_dir, preprocessor)
    hard = load_standard_hard_pairs(cfg.data.hard_pairs_path, preprocessor)
    logic_examples = load_standard_logic_examples(preprocessor)

    dev_items = viepaws["dev"]
    dev_scores = _score_pair_examples(cross_encoder, dev_items, cfg.evaluation.batch_size)
    dev_labels = np.asarray([item.label for item in dev_items], dtype=np.int64)
    threshold = float(cross_encoder.threshold)

    hard_val_items = hard.get("validation", [])
    hard_val_scores = _score_pair_examples(cross_encoder, hard_val_items, cfg.evaluation.batch_size)
    logic_scores = _score_pair_examples(cross_encoder, logic_examples, cfg.evaluation.batch_size)

    payload: dict[str, Any] = {
        "stage": 1,
        "split": "dev",
        "model_name": cross_encoder.model_name,
        "temperature": float(cross_encoder.temperature),
        "threshold": threshold,
        "dev_viepaws": asdict(compute_classification_metrics(dev_scores, dev_labels, threshold)),
        "hard_pairs_val": (
            evaluate_grouped_pairs(hard_val_items, hard_val_scores, threshold)
            if hard_val_items
            else {}
        ),
        "standard_logic_examples": _example_rows(logic_examples, logic_scores, threshold),
    }

    if write_reports:
        reports_dir = Path(cfg.evaluation.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "cross_encoder_stage1_dev.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (reports_dir / "cross_encoder_stage1_dev.md").write_text(
            _render_stage1_dev_md(payload),
            encoding="utf-8",
        )
    return payload


def evaluate_stage1_test(
    cross_encoder: CrossEncoderPredictorProtocol,
    cfg: CrossEncoderAppConfig,
    *,
    sbert_config_path: str | Path | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Evaluate a locked Stage 1 cross-encoder on ViePAWS test (all & unseen) and hard pairs."""
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    viepaws = load_viepaws_datasets(cfg.data.viepaws_dir, preprocessor)
    hard = load_standard_hard_pairs(cfg.data.hard_pairs_path, preprocessor)
    logic_examples = load_standard_logic_examples(preprocessor)

    test_items = viepaws["test"]
    test_scores = _score_pair_examples(cross_encoder, test_items, cfg.evaluation.batch_size)
    test_labels = np.asarray([item.label for item in test_items], dtype=np.int64)
    unseen_mask = np.asarray([item.is_unseen for item in test_items], dtype=bool)
    threshold = float(cross_encoder.threshold)

    hard_test_items = hard.get("test", [])
    hard_test_scores = _score_pair_examples(
        cross_encoder, hard_test_items, cfg.evaluation.batch_size
    )
    hard_ex_items = hard.get("examples", [])
    hard_ex_scores = _score_pair_examples(cross_encoder, hard_ex_items, cfg.evaluation.batch_size)
    logic_scores = _score_pair_examples(cross_encoder, logic_examples, cfg.evaluation.batch_size)

    sbert_baseline = _optional_sbert_baseline(
        sbert_config_path, hard_test_items, logic_examples, test_items
    )
    sbert_logic_scores = (
        sbert_baseline.pop("logic_scores") if isinstance(sbert_baseline, dict) else None
    )
    sbert_thr = sbert_baseline["threshold"] if isinstance(sbert_baseline, dict) else None

    unseen_metrics = (
        asdict(
            compute_classification_metrics(
                test_scores[unseen_mask], test_labels[unseen_mask], threshold
            )
        )
        if np.any(unseen_mask)
        else {}
    )

    payload: dict[str, Any] = {
        "stage": 1,
        "split": "test",
        "model_name": cross_encoder.model_name,
        "temperature": float(cross_encoder.temperature),
        "threshold": threshold,
        "test_viepaws_all": asdict(
            compute_classification_metrics(test_scores, test_labels, threshold)
        ),
        "test_viepaws_unseen": unseen_metrics,
        "hard_pairs_test": (
            evaluate_grouped_pairs(hard_test_items, hard_test_scores, threshold)
            if hard_test_items
            else {}
        ),
        "hard_pairs_examples": _example_rows(hard_ex_items, hard_ex_scores, threshold),
        "standard_logic_examples": _example_rows(
            logic_examples,
            logic_scores,
            threshold,
            sbert_scores=sbert_logic_scores,
            sbert_threshold=sbert_thr,
        ),
        "sbert_baseline": sbert_baseline,
    }

    if write_reports:
        reports_dir = Path(cfg.evaluation.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "cross_encoder_stage1_test.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (reports_dir / "cross_encoder_stage1_test.md").write_text(
            _render_stage1_test_md(payload),
            encoding="utf-8",
        )
    return payload


def evaluate_vilexnorm(
    cross_encoder: CrossEncoderPredictorProtocol,
    csv_path: str | Path,
    cfg: CrossEncoderAppConfig,
    preprocessor: TextPreprocessor | None = None,
) -> dict[str, Any]:
    """Evaluate label-1 recall on filtered ViLexNorm pairs and report filter ratio."""
    prep = preprocessor or TextPreprocessor.from_config(cfg.preprocessing)
    items, stats = load_vilexnorm_split(csv_path, prep)
    scores = _score_pair_examples(cross_encoder, items, cfg.evaluation.batch_size)
    threshold = float(cross_encoder.threshold)
    preds = (scores >= threshold).astype(np.int64) if scores.size else np.empty(0, dtype=np.int64)
    correct = int(np.sum(preds == 1))
    recall_1 = float(correct / len(items)) if items else 0.0
    return {
        "original_count": stats.original_count,
        "filtered_count": stats.filtered_count,
        "dropped_count": stats.dropped_count,
        "filtered_ratio": f"{stats.filtered_count}/{stats.original_count}",
        "correct_label1": correct,
        "recall_label1": recall_1,
        "mean_score": float(np.mean(scores)) if scores.size else 0.0,
        "threshold": threshold,
    }


def _render_stage2_markdown(payload: dict[str, Any], title: str) -> str:
    vl = payload["vilexnorm"]
    ch = payload["chat_pairs"]["overall"]
    ch_cats = payload["chat_pairs"]["by_category"]
    vp_all = payload["viepaws_all"]
    lines = [
        f"# {title}",
        "",
        f"- **Model:** `{payload['model_name']}` (stage `{payload['stage']}`)",
        f"- **Temperature:** `{payload['temperature']:.4f}` · "
        f"**Ngưỡng:** `{payload['threshold']:.4f}`",
        "",
        "## 1. ViLexNorm (sau lọc cặp trùng khớp)",
        "",
        f"- **Số cặp sau lọc / tổng gốc:** `{vl['filtered_ratio']}`",
        f"- **Tỷ lệ đoán đúng nhãn 1 (Recall):** `{vl['recall_label1']:.4f}` "
        f"({vl['correct_label1']}/{vl['filtered_count']})",
        "",
        "## 2. Câu chat có nhãn (`data/chat_pairs/`)",
        "",
        "| Nhóm | Số cặp | F1 | Precision | Recall | FPR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Tất cả | {ch['num_pairs']} | {ch['f1']:.4f} | {ch['precision']:.4f} "
        f"| {ch['recall']:.4f} | {ch['fpr']:.4f} |",
    ]
    for cat, m in ch_cats.items():
        lines.append(
            f"| {cat} | {m['num_pairs']} | {m['f1']:.4f} | {m['precision']:.4f} "
            f"| {m['recall']:.4f} | {m['fpr']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 3. Kiểm tra không hồi quy trên văn phong chuẩn (ViePAWS)",
            "",
            f"- **ViePAWS F1:** `{vp_all['f1']:.4f}` (Precision={vp_all['precision']:.4f}, "
            f"Recall={vp_all['recall']:.4f}, FPR={vp_all['fpr']:.4f})",
        ]
    )
    if payload.get("viepaws_unseen"):
        vu = payload["viepaws_unseen"]
        lines.append(f"- **ViePAWS Unseen F1:** `{vu['f1']:.4f}` (n={vu['num_pairs']})")
    return "\n".join(lines) + "\n"


def evaluate_stage2_dev(
    cross_encoder: CrossEncoderPredictorProtocol,
    cfg: CrossEncoderAppConfig,
    *,
    stage1_baseline_dev_f1: float | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Evaluate Stage 1 or Stage 2 cross-encoder on ViLexNorm dev, chat dev, and ViePAWS dev."""
    prep = TextPreprocessor.from_config(cfg.preprocessing)
    vilex_dev_csv = Path(cfg.data.vilexnorm_dir) / "dev.csv"
    chat_dev_jsonl = Path(cfg.data.chat_pairs_dir) / "dev.jsonl"

    vilex_res = evaluate_vilexnorm(cross_encoder, vilex_dev_csv, cfg, preprocessor=prep)
    chat_items = load_chat_pairs_jsonl(chat_dev_jsonl, prep)
    chat_scores = _score_pair_examples(cross_encoder, chat_items, cfg.evaluation.batch_size)
    threshold = float(cross_encoder.threshold)
    chat_res = evaluate_grouped_pairs(chat_items, chat_scores, threshold)

    viepaws = load_viepaws_datasets(cfg.data.viepaws_dir, prep)
    vp_dev = viepaws["dev"]
    vp_scores = _score_pair_examples(cross_encoder, vp_dev, cfg.evaluation.batch_size)
    vp_labels = np.asarray([item.label for item in vp_dev], dtype=np.int64)
    vp_metrics = asdict(compute_classification_metrics(vp_scores, vp_labels, threshold))

    chat_overall = chat_res["overall"]
    meets_recall = chat_overall["recall"] >= cfg.evaluation.stage2_min_recall
    meets_fpr = chat_overall["fpr"] <= cfg.evaluation.stage2_max_fpr
    no_regression = (
        True
        if stage1_baseline_dev_f1 is None
        else vp_metrics["f1"] >= stage1_baseline_dev_f1 - 1e-4
    )

    payload: dict[str, Any] = {
        "stage": getattr(cross_encoder, "stage", 2),
        "split": "dev",
        "model_name": cross_encoder.model_name,
        "temperature": float(cross_encoder.temperature),
        "threshold": threshold,
        "vilexnorm_dev": vilex_res,
        "vilexnorm": vilex_res,
        "chat_dev": chat_res,
        "chat_pairs": chat_res,
        "viepaws_dev": vp_metrics,
        "viepaws_all": vp_metrics,
        "go_no_go": {
            "meets_recall": meets_recall,
            "meets_fpr": meets_fpr,
            "no_regression_viepaws": no_regression,
            "ready": bool(meets_recall and meets_fpr and no_regression),
        },
    }

    if write_reports:
        reports_dir = Path(cfg.evaluation.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "cross_encoder_stage2_dev.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (reports_dir / "cross_encoder_stage2_dev.md").write_text(
            _render_stage2_markdown(
                payload, "Báo cáo Đánh giá Cross-Encoder Giai đoạn 2 (Dev — Chat/Teencode)"
            ),
            encoding="utf-8",
        )
    return payload


def evaluate_stage2_test(
    cross_encoder: CrossEncoderPredictorProtocol,
    cfg: CrossEncoderAppConfig,
    *,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Evaluate locked Stage 2 checkpoint on ViePAWS test, ViLexNorm test, and chat test."""
    prep = TextPreprocessor.from_config(cfg.preprocessing)
    vilex_test_csv = Path(cfg.data.vilexnorm_dir) / "test.csv"
    chat_test_jsonl = Path(cfg.data.chat_pairs_dir) / "test.jsonl"

    vilex_res = evaluate_vilexnorm(cross_encoder, vilex_test_csv, cfg, preprocessor=prep)
    chat_items = load_chat_pairs_jsonl(chat_test_jsonl, prep)
    chat_scores = _score_pair_examples(cross_encoder, chat_items, cfg.evaluation.batch_size)
    threshold = float(cross_encoder.threshold)
    chat_res = evaluate_grouped_pairs(chat_items, chat_scores, threshold)

    viepaws = load_viepaws_datasets(cfg.data.viepaws_dir, prep)
    vp_test = viepaws["test"]
    vp_scores = _score_pair_examples(cross_encoder, vp_test, cfg.evaluation.batch_size)
    vp_labels = np.asarray([item.label for item in vp_test], dtype=np.int64)
    unseen_mask = np.asarray([item.is_unseen for item in vp_test], dtype=bool)
    vp_all_m = asdict(compute_classification_metrics(vp_scores, vp_labels, threshold))
    vp_unseen_m = (
        asdict(
            compute_classification_metrics(
                vp_scores[unseen_mask], vp_labels[unseen_mask], threshold
            )
        )
        if np.any(unseen_mask)
        else {}
    )

    hard = load_standard_hard_pairs(cfg.data.hard_pairs_path, prep)
    hard_test = hard.get("test", [])
    hard_scores = _score_pair_examples(cross_encoder, hard_test, cfg.evaluation.batch_size)

    payload: dict[str, Any] = {
        "stage": getattr(cross_encoder, "stage", 2),
        "split": "test",
        "model_name": cross_encoder.model_name,
        "temperature": float(cross_encoder.temperature),
        "threshold": threshold,
        "vilexnorm_test": vilex_res,
        "vilexnorm": vilex_res,
        "chat_test": chat_res,
        "chat_pairs": chat_res,
        "viepaws_test_all": vp_all_m,
        "viepaws_all": vp_all_m,
        "viepaws_unseen": vp_unseen_m,
        "hard_pairs_test": (
            evaluate_grouped_pairs(hard_test, hard_scores, threshold) if hard_test else {}
        ),
    }

    if write_reports:
        reports_dir = Path(cfg.evaluation.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "cross_encoder_stage2_test.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (reports_dir / "cross_encoder_stage2_test.md").write_text(
            _render_stage2_markdown(
                payload, "Báo cáo Đánh giá Cross-Encoder Giai đoạn 2 (Test Cuối)"
            ),
            encoding="utf-8",
        )
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate PhoBERT Cross-Encoder (Stage 1 & 2).")
    parser.add_argument(
        "--config",
        default="configs/cross_encoder_config.yaml",
        help="Path to cross-encoder YAML config.",
    )
    parser.add_argument(
        "--stage",
        default="2",
        choices=["1", "2-eval", "2"],
        help="Evaluation stage: 1, 2-eval (Stage 1 ckpt on chat dev), or 2.",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
        help="Evaluation split.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional checkpoint directory override.",
    )
    parser.add_argument(
        "--sbert-config",
        default="configs/train_config.yaml",
        help="Optional SBERT v1 config for baseline comparison on test.",
    )
    args = parser.parse_args(argv)

    cfg = load_cross_encoder_config(args.config)
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
    elif args.stage in {"1", "2-eval"} and Path(cfg.model.stage1_dir).is_dir():
        ckpt_dir = Path(cfg.model.stage1_dir)
    else:
        ckpt_dir = Path(cfg.model.best_model_dir)

    cross_encoder = PhoBERTCrossEncoder.load(
        ckpt_dir,
        preprocessor=preprocessor,
        expected_max_length=cfg.model.max_length,
        expected_truncation=cfg.model.truncation,
        expected_symmetry_mode=cfg.model.symmetry_mode,
        fp16=cfg.training.stage1.fp16,
    )

    if args.stage == "1":
        if args.split == "dev":
            res = evaluate_stage1_dev(cross_encoder, cfg, write_reports=True)
            m = res["dev_viepaws"]
            print(
                f"[Stage 1 Dev] F1={m['f1']:.4f}, P={m['precision']:.4f}, R={m['recall']:.4f}, "
                f"FPR={m['fpr']:.4f}, T={res['temperature']:.4f}, thr={res['threshold']:.4f}"
            )
        else:
            res = evaluate_stage1_test(
                cross_encoder, cfg, sbert_config_path=args.sbert_config, write_reports=True
            )
            m_all = res["test_viepaws_all"]
            m_unseen = res["test_viepaws_unseen"]
            print(
                f"[Stage 1 Test] All F1={m_all['f1']:.4f} (n={m_all['num_pairs']}), "
                f"Unseen F1={m_unseen.get('f1', 0.0):.4f} (n={m_unseen.get('num_pairs', 0)})"
            )
        return

    if args.split == "dev":
        res = evaluate_stage2_dev(cross_encoder, cfg, write_reports=True)
        ch = res["chat_dev"]["overall"]
        vl = res["vilexnorm_dev"]
        print(
            f"[{args.stage} Dev] Chat Recall={ch['recall']:.4f}, FPR={ch['fpr']:.4f}, "
            f"F1={ch['f1']:.4f}, ViLexNorm={vl['recall_label1']:.4f} ({vl['filtered_ratio']})"
        )
    else:
        res = evaluate_stage2_test(cross_encoder, cfg, write_reports=True)
        ch = res["chat_test"]["overall"]
        vp = res["viepaws_test_all"]
        print(
            f"[Stage 2 Test] Chat F1={ch['f1']:.4f} (Recall={ch['recall']:.4f}, "
            f"FPR={ch['fpr']:.4f}), ViePAWS F1={vp['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
