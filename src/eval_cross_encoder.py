from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import load_cross_encoder_config
from src.cross_encoder import PhoBERTCrossEncoder, logits_to_probs
from src.preprocessing import TextPreprocessor


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Tính Expected Calibration Error (ECE) với n_bins khoảng đều trên [0, 1]."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc_bin = float(np.mean(labels[mask]))
        conf_bin = float(np.mean(probs[mask]))
        ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


def evaluate_split(
    ce: PhoBERTCrossEncoder,
    split_path: Path,
    batch_size: int,
) -> dict[str, Any]:
    """Đánh giá chi tiết PhoBERTCrossEncoder trên một tập dữ liệu ViePAWS."""
    items: list[dict[str, Any]] = json.loads(split_path.read_text(encoding="utf-8"))
    pairs = [(str(x["sentence1"]), str(x["sentence2"])) for x in items]
    labels = np.array([int(x["label"]) for x in items], dtype=np.int64)

    # Raw logits (với canonical_sort để khớp predict())
    if ce.symmetry_mode == "canonical_sort":
        proc_pairs = [
            (ce.preprocessor.process(a), ce.preprocessor.process(b)) for a, b in pairs
        ]
        ordered = [(a, b) if a <= b else (b, a) for a, b in proc_pairs]
        raw_logits = ce.predict_logits(ordered, batch_size=batch_size, preprocess=False)
        raw_probs = logits_to_probs(raw_logits, temperature=1.0)
    else:
        raw_probs = ce.predict(pairs, batch_size=batch_size, preprocess=True)

    cal_probs = ce.predict(pairs, batch_size=batch_size, preprocess=True)
    preds = (cal_probs >= ce.threshold).astype(np.int64)

    tn, fp, fn, tp = [int(v) for v in confusion_matrix(labels, preds, labels=[0, 1]).ravel()]

    metrics = {
        "n_samples": len(items),
        "threshold": float(ce.threshold),
        "temperature": float(ce.temperature),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, cal_probs)),
        "pr_auc": float(average_precision_score(labels, cal_probs)),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "calibration_before_ts": {
            "nll": float(log_loss(labels, np.clip(raw_probs, 1e-7, 1 - 1e-7))),
            "brier": float(brier_score_loss(labels, raw_probs)),
            "ece": compute_ece(raw_probs, labels),
        },
        "calibration_after_ts": {
            "nll": float(log_loss(labels, np.clip(cal_probs, 1e-7, 1 - 1e-7))),
            "brier": float(brier_score_loss(labels, cal_probs)),
            "ece": compute_ece(cal_probs, labels),
        },
    }

    # Phân tích theo type
    by_type_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    errors: list[dict[str, Any]] = []
    corrects: list[dict[str, Any]] = []

    for item, prob, pred in zip(items, cal_probs.tolist(), preds.tolist(), strict=True):
        label = int(item["label"])
        item_type = str(item.get("type", "unknown"))
        is_correct = pred == label
        record = {
            "id": item.get("id", ""),
            "sentence1": item["sentence1"],
            "sentence2": item["sentence2"],
            "label": label,
            "pred": pred,
            "score": round(float(prob), 6),
            "type": item_type,
            "jac_score": item.get("jac_score"),
            "bleu_score": item.get("bleu_score"),
            "outcome": (
                "TP" if label == 1 and pred == 1
                else "TN" if label == 0 and pred == 0
                else "FP" if label == 0 and pred == 1
                else "FN"
            ),
        }
        by_type_records[item_type].append(record)
        if is_correct:
            corrects.append(record)
        else:
            errors.append(record)

    type_breakdown: dict[str, Any] = {}
    for item_type, recs in sorted(by_type_records.items()):
        n_total = len(recs)
        n_correct = sum(1 for r in recs if r["label"] == r["pred"])
        n_wrong = n_total - n_correct
        scores_arr = np.array([r["score"] for r in recs], dtype=np.float64)
        type_breakdown[item_type] = {
            "label": recs[0]["label"],
            "total": n_total,
            "correct": n_correct,
            "wrong": n_wrong,
            "accuracy": round(n_correct / n_total, 6) if n_total else 0.0,
            "mean_score": round(float(np.mean(scores_arr)), 6),
            "median_score": round(float(np.median(scores_arr)), 6),
        }

    # Sắp xếp lỗi: FP theo score giảm dần (tự tin sai nhất), FN theo score tăng dần (bỏ sót nặng nhất)
    fp_list = sorted(
        [e for e in errors if e["outcome"] == "FP"],
        key=lambda x: x["score"],
        reverse=True,
    )
    fn_list = sorted(
        [e for e in errors if e["outcome"] == "FN"],
        key=lambda x: x["score"],
    )

    # Sắp xếp ca đúng: TN có jac_score cao nhất (khó nhất mà vẫn phân biệt đúng), TP tiêu biểu
    tp_list = sorted(
        [c for c in corrects if c["outcome"] == "TP"],
        key=lambda x: (x["jac_score"] if x["jac_score"] is not None else 100.0, -x["score"]),
    )
    tn_list = sorted(
        [c for c in corrects if c["outcome"] == "TN"],
        key=lambda x: (-(x["jac_score"] if x["jac_score"] is not None else 0.0), x["score"]),
    )

    return {
        "metrics": metrics,
        "type_breakdown": type_breakdown,
        "error_counts_by_type": dict(Counter(e["type"] for e in errors)),
        "false_positives": fp_list,
        "false_negatives": fn_list,
        "true_positives_hard_examples": tp_list[:20],
        "true_negatives_hard_examples": tn_list[:20],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đánh giá PhoBERT Cross-Encoder trên ViePAWS dev & test."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cross_encoder_config.yaml",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/viepaws_eval_results.json",
    )
    args = parser.parse_args()

    cfg = load_cross_encoder_config(args.config)
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    ce = PhoBERTCrossEncoder.load(
        cfg.model.best_model_dir,
        preprocessor=preprocessor,
        expected_max_length=cfg.model.max_length,
        expected_truncation=cfg.model.truncation,
        expected_symmetry_mode=cfg.model.symmetry_mode,
        fp16=cfg.training.stage1.fp16,
    )

    viepaws_dir = Path(cfg.data.viepaws_dir)
    dev_eval = evaluate_split(ce, viepaws_dir / "dev.json", cfg.evaluation.batch_size)
    test_eval = evaluate_split(ce, viepaws_dir / "test.json", cfg.evaluation.batch_size)

    payload = {
        "model_name": cfg.model.backbone_name,
        "checkpoint_dir": cfg.model.best_model_dir,
        "dev": dev_eval,
        "test": test_eval,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    tm = test_eval["metrics"]
    cm = tm["confusion_matrix"]
    print(f"=== KẾT QUẢ TRÊN TEST ({tm['n_samples']} cặp) ===")
    print(
        f"Accuracy={tm['accuracy']:.4f} | Precision={tm['precision']:.4f} | "
        f"Recall={tm['recall']:.4f} | F1={tm['f1']:.4f} | "
        f"ROC-AUC={tm['roc_auc']:.4f} | PR-AUC={tm['pr_auc']:.4f}"
    )
    print(f"TP={cm['tp']}, FP={cm['fp']}, TN={cm['tn']}, FN={cm['fn']}")
    print("Phân rã theo type:")
    for t, info in test_eval["type_breakdown"].items():
        print(
            f"  - {t}: {info['correct']}/{info['total']} đúng "
            f"({info['accuracy']*100:.2f}%), sai {info['wrong']}"
        )


if __name__ == "__main__":
    main()
