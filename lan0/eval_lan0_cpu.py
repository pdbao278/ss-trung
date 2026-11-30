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

import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from src.cross_encoder import PhoBERTCrossEncoder  # noqa: E402
from src.eval_cross_encoder import evaluate_split  # noqa: E402
from src.preprocessing import TextPreprocessor  # noqa: E402
from src.train_cross_encoder_v2 import load_v2_config  # noqa: E402


def main() -> None:
    """Chạy đánh giá baseline trên CPU với PhoBERT gốc chưa fine-tune (lan0)."""
    cfg = load_v2_config("configs/cross_encoder_v2_config.yaml")
    torch.manual_seed(cfg.seed)

    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.backbone_name, num_labels=2)

    ce = PhoBERTCrossEncoder(
        model=model,
        tokenizer=tokenizer,
        preprocessor=preprocessor,
        max_length=cfg.max_length,
        truncation=cfg.truncation,
        symmetry_mode=cfg.symmetry_mode,
        temperature=1.0,
        threshold=0.5,
        stage=0,
        model_name=cfg.backbone_name,
        device="cpu",
        fp16=False,
    )

    test_path = Path(cfg.data_dir) / "test.json"
    print(f"Bat dau danh gia {test_path} tren CPU (batch_size=8)...", flush=True)
    start = time.perf_counter()
    test_eval = evaluate_split(ce, test_path, batch_size=8)
    elapsed = time.perf_counter() - start

    out_dir = Path(__file__).resolve().parent
    payload = {
        "model_name": cfg.backbone_name,
        "fine_tuned": False,
        "device": "cpu",
        "seed": cfg.seed,
        "test_path": str(test_path),
        "elapsed_seconds": round(elapsed, 2),
        "test": test_eval,
    }
    (out_dir / "lan0_eval_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    m = test_eval["metrics"]
    cm = m["confusion_matrix"]
    lines = [
        "# Kết quả Baseline Lần 0 (`lan0` — PhoBERT gốc chưa fine-tune)",
        "",
        f"- **Mô hình:** `{cfg.backbone_name}` (head phân loại khởi tạo ngẫu nhiên với `seed={cfg.seed}`)",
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

    (out_dir / "lan0_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Hoàn tất lan0 trên CPU ({elapsed:.2f}s): "
        f"Acc={m['accuracy']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
        f"F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
