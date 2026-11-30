from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from src.eval_cross_encoder import evaluate_split  # noqa: E402
from src.preprocessing import TextPreprocessor  # noqa: E402
from src.train_cross_encoder_v2 import load_v2_config  # noqa: E402

BI_ENCODER_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"


class VietnameseBiEncoderEvaluator:
    """Wrapper Bi-Encoder tương thích giao diện `evaluate_split` để chấm cặp câu trên CPU."""

    def __init__(
        self,
        model: SentenceTransformer,
        preprocessor: TextPreprocessor,
        *,
        threshold: float = 0.5,
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.threshold = float(threshold)
        self.temperature = 1.0
        self.symmetry_mode = "bi_encoder_cosine"

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 8,
        preprocess: bool = True,
    ) -> np.ndarray:
        """Tính điểm cosine similarity (cắt về [0, 1]) cho từng cặp câu."""
        if not pairs:
            return np.empty(0, dtype=np.float64)

        if preprocess:
            sentences_a = [self.preprocessor.process(a) for a, _ in pairs]
            sentences_b = [self.preprocessor.process(b) for _, b in pairs]
        else:
            sentences_a = [a for a, _ in pairs]
            sentences_b = [b for _, b in pairs]

        emb_a = self.model.encode(
            sentences_a,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb_b = self.model.encode(
            sentences_b,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        cosine_scores = np.sum(np.asarray(emb_a) * np.asarray(emb_b), axis=1)
        return np.clip(cosine_scores, 0.0, 1.0).astype(np.float64)


def main() -> None:
    """Chạy đánh giá baseline Bi-Encoder trên CPU với bkai-foundation-models/vietnamese-bi-encoder."""
    cfg = load_v2_config("configs/cross_encoder_v2_config.yaml")
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)

    print(f"Đang nạp mô hình {BI_ENCODER_MODEL} trên CPU...", flush=True)
    bi_model = SentenceTransformer(BI_ENCODER_MODEL, device="cpu")
    evaluator = VietnameseBiEncoderEvaluator(bi_model, preprocessor, threshold=0.5)

    test_path = Path(cfg.data_dir) / "test.json"
    print(f"Bắt đầu đánh giá {test_path} trên CPU (batch_size=8)...", flush=True)
    start = time.perf_counter()
    test_eval = evaluate_split(evaluator, test_path, batch_size=8)
    elapsed = time.perf_counter() - start

    out_dir = Path(__file__).resolve().parent
    payload = {
        "model_name": BI_ENCODER_MODEL,
        "architecture": "bi-encoder",
        "fine_tuned": False,
        "device": "cpu",
        "seed": cfg.seed,
        "test_path": str(test_path),
        "elapsed_seconds": round(elapsed, 2),
        "test": test_eval,
    }
    (out_dir / "lan0_v2_eval_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    m = test_eval["metrics"]
    cm = m["confusion_matrix"]
    lines = [
        "# Kết quả Baseline Lần 0 v2 (`lan0_v2` — Bi-Encoder chưa fine-tune trên ViePAWS)",
        "",
        f"- **Mô hình:** `{BI_ENCODER_MODEL}` (Bi-Encoder, cosine similarity chuẩn hóa về `[0, 1]`)",
        f"- **Tập kiểm thử:** `{test_path}` (`{m['n_samples']}` mẫu)",
        f"- **Thiết bị / Thời gian:** `cpu` / `{elapsed:.2f}s`",
        f"- **Ngưỡng:** `{m['threshold']:.4f}`",
        "",
        "## Chỉ số tổng thể",
        "",
        "| Metric | Giá trị |",
        "| :--- | :---: |",
        f"| Accuracy | `{m['accuracy']:.4f}` |",
        f"| Precision | `{m['precision']:.4f}` |",
        f"| Recall | `{m['recall']:.4f}` |",
        f"| F1 | `{m['f1']:.4f}` |",
        f"| ROC-AUC | `{m['roc_auc']:.4f}` |",
        f"| PR-AUC | `{m['pr_auc']:.4f}` |",
        f"| Confusion Matrix | `TP={cm['tp']}, FP={cm['fp']}, TN={cm['tn']}, FN={cm['fn']}` |",
        "",
        "## Phân rã theo `type`",
        "",
        "| Type | Đúng / Tổng | Accuracy |",
        "| :--- | :---: | :---: |",
    ]
    for t, info in test_eval["type_breakdown"].items():
        lines.append(f"| `{t}` | {info['correct']}/{info['total']} | `{info['accuracy']*100:.2f}%` |")

    (out_dir / "lan0_v2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Hoàn tất lan0_v2 trên CPU ({elapsed:.2f}s): "
        f"Acc={m['accuracy']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
        f"F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
