from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    logging as hf_logging,
)

from src.config import CrossEncoderAppConfig, load_cross_encoder_config
from src.cross_encoder import PhoBERTCrossEncoder, fit_temperature, logits_to_probs
from src.preprocessing import TextPreprocessor

hf_logging.set_verbosity_error()


@dataclass(frozen=True)
class PairSample:
    """Một cặp câu đã tiền xử lý kèm nhãn nhị phân."""

    text_a: str
    text_b: str
    label: int


class PairDataset(Dataset[PairSample]):
    """Dataset PyTorch cho các cặp câu Cross-Encoder."""

    def __init__(self, samples: list[PairSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> PairSample:
        return self.samples[idx]


def set_seed(seed: int) -> None:
    """Cố định seed cho Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_viepaws_split(
    path: Path,
    preprocessor: TextPreprocessor,
    *,
    bidirectional_augment: bool = False,
) -> list[PairSample]:
    """Đọc tập dữ liệu ViePAWS JSON và áp dụng TextPreprocessor nhất quán."""
    raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    samples: list[PairSample] = []
    for item in raw_items:
        proc_a = preprocessor.process(str(item["sentence1"]))
        proc_b = preprocessor.process(str(item["sentence2"]))
        label = int(item["label"])
        if not proc_a or not proc_b:
            continue
        samples.append(PairSample(text_a=proc_a, text_b=proc_b, label=label))
        if bidirectional_augment and proc_a != proc_b:
            samples.append(PairSample(text_a=proc_b, text_b=proc_a, label=label))
    return samples


def find_optimal_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float]:
    """Tìm ngưỡng trên [0.05, 0.95] tối đa hóa F1 (hòa F1 ưu tiên ngưỡng cao hơn)."""
    best_f1 = -1.0
    best_thr = 0.5
    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), probs]))
    candidates = candidates[(candidates >= 0.05) & (candidates <= 0.95)]
    for thr in candidates:
        preds = (probs >= thr).astype(np.int64)
        score = float(f1_score(labels, preds, zero_division=0))
        if score > best_f1 + 1e-12 or (abs(score - best_f1) <= 1e-12 and thr > best_thr):
            best_f1 = score
            best_thr = float(thr)
    return best_thr, best_f1


def evaluate_dev_logits(
    model: Any,
    tokenizer: Any,
    preprocessor: TextPreprocessor,
    dev_samples: list[PairSample],
    cfg: CrossEncoderAppConfig,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính raw logits trên tập dev theo đúng symmetry_mode của cấu hình."""
    ce = PhoBERTCrossEncoder(
        model=model,
        tokenizer=tokenizer,
        preprocessor=preprocessor,
        max_length=cfg.model.max_length,
        truncation=cfg.model.truncation,
        symmetry_mode=cfg.model.symmetry_mode,
        temperature=1.0,
        threshold=0.5,
        stage=1,
        model_name=cfg.model.backbone_name,
        device=device,
        fp16=cfg.training.stage1.fp16,
    )
    if cfg.model.symmetry_mode == "canonical_sort":
        pairs = [
            (s.text_a, s.text_b) if s.text_a <= s.text_b else (s.text_b, s.text_a)
            for s in dev_samples
        ]
        logits = ce.predict_logits(
            pairs, batch_size=cfg.evaluation.batch_size, preprocess=False
        )
    else:
        pairs_fb: list[tuple[str, str]] = []
        for s in dev_samples:
            pairs_fb.append((s.text_a, s.text_b))
            pairs_fb.append((s.text_b, s.text_a))
        raw_logits = ce.predict_logits(
            pairs_fb, batch_size=cfg.evaluation.batch_size, preprocess=False
        )
        logits = 0.5 * (raw_logits[0::2] + raw_logits[1::2])

    labels = np.array([s.label for s in dev_samples], dtype=np.int64)
    return logits, labels


def train(cfg: CrossEncoderAppConfig) -> dict[str, Any]:
    """Huấn luyện vinai/phobert-base-v2 Cross-Encoder trên ViePAWS và lưu best artifact."""
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(cfg.training.stage1.fp16 and device == "cuda")

    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    viepaws_dir = Path(cfg.data.viepaws_dir)
    train_samples = load_viepaws_split(
        viepaws_dir / "train.json",
        preprocessor,
        bidirectional_augment=cfg.training.stage1.bidirectional_augment,
    )
    dev_samples = load_viepaws_split(
        viepaws_dir / "dev.json",
        preprocessor,
        bidirectional_augment=False,
    )

    print(
        f"Thiết bị: {device} (fp16={use_fp16}) | "
        f"Train samples: {len(train_samples)} | Dev samples: {len(dev_samples)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.backbone_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model.backbone_name,
        num_labels=2,
    )
    if device == "cuda":
        model.gradient_checkpointing_enable()
    model.to(device)

    def _collate(batch: list[PairSample]) -> dict[str, torch.Tensor]:
        left = [item.text_a for item in batch]
        right = [item.text_b for item in batch]
        labels = torch.tensor([item.label for item in batch], dtype=torch.long)
        encoded = tokenizer(
            left,
            right,
            padding=True,
            truncation=cfg.model.truncation,
            max_length=cfg.model.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded

    train_loader = DataLoader(
        PairDataset(train_samples),
        batch_size=cfg.training.stage1.batch_size,
        shuffle=True,
        collate_fn=_collate,
    )

    grad_accum = cfg.training.stage1.grad_accum_steps
    total_optim_steps = math.ceil(len(train_loader) / grad_accum) * cfg.training.stage1.epochs
    warmup_steps = int(total_optim_steps * cfg.training.stage1.warmup_ratio)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": cfg.training.stage1.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters, lr=cfg.training.stage1.learning_rate
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_dev_f1 = -1.0
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_dir = Path(cfg.model.best_model_dir)
    stage1_dir = Path(cfg.model.stage1_dir)
    stage1_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.training.stage1.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        print(f"Bắt đầu Epoch {epoch}/{cfg.training.stage1.epochs} (batches={len(train_loader)})...", flush=True)

        for step, batch in enumerate(train_loader, start=1):
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                outputs = model(**batch_dev)
                loss = outputs.loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(outputs.loss.item())

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % 200 == 0:
                avg_loss = running_loss / step
                print(
                    f"[Epoch {epoch}/{cfg.training.stage1.epochs}] step={step}/{len(train_loader)} train_loss={avg_loss:.4f}",
                    flush=True,
                )

        epoch_train_loss = running_loss / max(1, len(train_loader))
        if device == "cuda":
            torch.cuda.empty_cache()
        dev_logits, dev_labels = evaluate_dev_logits(
            model, tokenizer, preprocessor, dev_samples, cfg, device
        )
        dev_probs_raw = logits_to_probs(dev_logits, temperature=1.0)
        dev_preds_05 = (dev_probs_raw >= 0.5).astype(np.int64)
        dev_acc = float(accuracy_score(dev_labels, dev_preds_05))
        dev_f1 = float(f1_score(dev_labels, dev_preds_05, zero_division=0))
        dev_prec = float(precision_score(dev_labels, dev_preds_05, zero_division=0))
        dev_rec = float(recall_score(dev_labels, dev_preds_05, zero_division=0))

        epoch_info = {
            "epoch": epoch,
            "train_loss": round(epoch_train_loss, 6),
            "dev_acc_05": round(dev_acc, 6),
            "dev_f1_05": round(dev_f1, 6),
            "dev_prec_05": round(dev_prec, 6),
            "dev_rec_05": round(dev_rec, 6),
        }
        history.append(epoch_info)
        print(
            f"--> Epoch {epoch} hoàn tất | train_loss={epoch_train_loss:.4f} | "
            f"dev_acc={dev_acc:.4f} | dev_f1={dev_f1:.4f} (P={dev_prec:.4f}, R={dev_rec:.4f})",
            flush=True,
        )

        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            print(
                f"    Đã ghi nhận checkpoint tốt nhất mới (epoch {epoch}, dev_f1={dev_f1:.4f}) trên CPU RAM",
                flush=True,
            )

    if best_state_dict is None:
        raise RuntimeError("Không ghi nhận được checkpoint nào sau khi huấn luyện.")

    model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    del best_state_dict
    if best_dir.exists():
        shutil.rmtree(best_dir)
    ce_best = PhoBERTCrossEncoder(
        model=model,
        tokenizer=tokenizer,
        preprocessor=preprocessor,
        max_length=cfg.model.max_length,
        truncation=cfg.model.truncation,
        symmetry_mode=cfg.model.symmetry_mode,
        temperature=1.0,
        threshold=0.5,
        stage=1,
        model_name=cfg.model.backbone_name,
        device=device,
        fp16=cfg.training.stage1.fp16,
    )
    ce_best.save_artifacts(best_dir, model_name=cfg.model.backbone_name)
    print(f"Đã lưu checkpoint tốt nhất (epoch {best_epoch}) sang {best_dir}", flush=True)

    # Hiệu chỉnh Temperature Scaling & chọn ngưỡng tối ưu trên tập dev với checkpoint tốt nhất
    best_ce = PhoBERTCrossEncoder.load(
        best_dir,
        preprocessor=preprocessor,
        expected_max_length=cfg.model.max_length,
        expected_truncation=cfg.model.truncation,
        expected_symmetry_mode=cfg.model.symmetry_mode,
        device=device,
        fp16=cfg.training.stage1.fp16,
    )
    dev_logits, dev_labels = evaluate_dev_logits(
        best_ce.model, best_ce.tokenizer, preprocessor, dev_samples, cfg, device
    )
    temperature = (
        fit_temperature(dev_logits, dev_labels)
        if cfg.evaluation.fit_temperature
        else 1.0
    )
    cal_probs = logits_to_probs(dev_logits, temperature=temperature)
    best_thr, cal_dev_f1 = find_optimal_threshold(cal_probs, dev_labels)

    best_ce.temperature = float(temperature)
    best_ce.threshold = float(best_thr)
    metadata = best_ce.save_metadata(best_dir, model_name=cfg.model.backbone_name)

    summary = {
        "backbone_name": cfg.model.backbone_name,
        "seed": cfg.seed,
        "best_epoch": best_epoch,
        "best_dev_f1_at_05": round(best_dev_f1, 6),
        "calibrated_temperature": metadata.temperature,
        "calibrated_threshold": metadata.threshold,
        "calibrated_dev_f1": round(cal_dev_f1, 6),
        "fingerprint": metadata.fingerprint,
        "history": history,
    }
    (stage1_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nHoàn tất train! Best epoch={best_epoch}, T={metadata.temperature:.4f}, "
        f"threshold={metadata.threshold:.4f}, dev_F1={cal_dev_f1:.4f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện PhoBERT Cross-Encoder trên bộ dữ liệu ViePAWS."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cross_encoder_config.yaml",
        help="Đường dẫn tới file cấu hình YAML.",
    )
    args = parser.parse_args()
    cfg = load_cross_encoder_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
