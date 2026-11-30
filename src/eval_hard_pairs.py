from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.inference import CrossEncoderProtocol, DuplicateDetector
from src.preprocessing import TextPreprocessor


def load_hard_pairs_records(
    path: str | Path,
    splits: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Đọc tệp hard_pairs.json và chuyển đổi từng bộ 3 thành danh sách cặp có nhãn."""
    raw: dict[str, list[list[str]]] = json.loads(Path(path).read_text(encoding="utf-8"))
    target_splits = list(splits) if splits else list(raw.keys())
    records: list[dict[str, Any]] = []
    for split in target_splits:
        if split not in raw:
            raise ValueError(f"Không tìm thấy split {split!r} trong {path}")
        for idx, row in enumerate(raw[split]):
            if len(row) != 4:
                raise ValueError(f"Dòng {split}[{idx}] phải có đúng 4 phần tử: {row!r}")
            category, anchor, positive, negative = (str(x) for x in row)
            records.append(
                {
                    "split": split,
                    "category": category,
                    "sentence1": anchor,
                    "sentence2": positive,
                    "label": 1,
                }
            )
            records.append(
                {
                    "split": split,
                    "category": category,
                    "sentence1": anchor,
                    "sentence2": negative,
                    "label": 0,
                }
            )
    return records


def evaluate_hard_pairs(
    cross_encoder: CrossEncoderProtocol,
    preprocessor: TextPreprocessor,
    records: Sequence[dict[str, Any]],
    *,
    threshold: float | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Đánh giá mô hình trên danh sách cặp hard_pairs và thống kê theo nhóm điểm yếu."""
    active_threshold = float(cross_encoder.threshold if threshold is None else threshold)
    cleaned_pairs = [
        (preprocessor.clean(str(rec["sentence1"])), preprocessor.clean(str(rec["sentence2"])))
        for rec in records
    ]
    scores = cross_encoder.predict(cleaned_pairs, batch_size=batch_size)

    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    by_split: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    errors: list[dict[str, Any]] = []
    correct = 0

    for rec, (clean_a, clean_b), raw_score in zip(records, cleaned_pairs, scores, strict=True):
        score = float(raw_score)
        pred = int(score >= active_threshold)
        label = int(rec["label"])
        cat = str(rec["category"])
        split = str(rec["split"])
        ok = pred == label

        by_category[cat]["total"] += 1
        by_split[split]["total"] += 1
        if ok:
            correct += 1
            by_category[cat]["correct"] += 1
            by_split[split]["correct"] += 1
        else:
            errors.append(
                {
                    "split": split,
                    "category": cat,
                    "expected": label,
                    "predicted": pred,
                    "score": round(score, 6),
                    "sentence1": clean_a,
                    "sentence2": clean_b,
                }
            )

    total = len(records)
    return {
        "threshold": active_threshold,
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 6) if total else 0.0,
        "by_category": {
            cat: {
                **counts,
                "accuracy": round(counts["correct"] / counts["total"], 6)
                if counts["total"]
                else 0.0,
            }
            for cat, counts in sorted(by_category.items())
        },
        "by_split": {
            sp: {
                **counts,
                "accuracy": (
                    round(counts["correct"] / counts["total"], 6) if counts["total"] else 0.0
                ),
            }
            for sp, counts in by_split.items()
        },
        "error_count": len(errors),
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Chạy đánh giá các điểm yếu trên hard_pairs.json cho một hoặc nhiều cấu hình mô hình."""
    parser = argparse.ArgumentParser(
        description="Đánh giá Cross-Encoder theo từng nhóm điểm yếu trong data/hard_pairs.json."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["configs/cross_encoder_v2_config.yaml"],
        help="Danh sách file YAML cấu hình mô hình cần đánh giá.",
    )
    parser.add_argument(
        "--hard-pairs",
        default="data/hard_pairs.json",
        help="Đường dẫn tới tệp hard_pairs.json.",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="Các split muốn đánh giá (mặc định: tất cả).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ghi đè ngưỡng quyết định (mặc định dùng ngưỡng calibrated trong checkpoint).",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Đường dẫn lưu kết quả chi tiết ra JSON (tùy chọn).",
    )
    args = parser.parse_args(argv)

    records = load_hard_pairs_records(args.hard_pairs, splits=args.splits)
    all_results: dict[str, Any] = {}

    for cfg_path in args.configs:
        detector = DuplicateDetector.from_config(cfg_path)
        res = evaluate_hard_pairs(
            detector.cross_encoder,
            detector.preprocessor,
            records,
            threshold=args.threshold,
        )
        all_results[cfg_path] = res
        print(
            f"=== {cfg_path} (thr={res['threshold']:.4f}) ===\n"
            f"Tổng: {res['correct']}/{res['total']} ({res['accuracy']*100:.2f}%)"
        )
        for cat, info in res["by_category"].items():
            pct = info["accuracy"] * 100
            print(f"  - {cat:18s}: {info['correct']:2d}/{info['total']:2d} ({pct:.2f}%)")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
