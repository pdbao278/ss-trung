from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.optimize import minimize_scalar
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
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    logging as hf_logging,
)

from src.config import PreprocessingConfig, VALID_SYMMETRY_MODES, VALID_TRUNCATION_STRATEGIES
from src.cross_encoder import PhoBERTCrossEncoder, fit_temperature, logits_to_probs
from src.eval_cross_encoder import compute_ece
from src.preprocessing import TextPreprocessor

hf_logging.set_verbosity_error()
_MULTISPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class V2Config:
    """Cấu hình huấn luyện & hiệu chuẩn Cross-Encoder v2 (kết hợp kinh nghiệm 2 phiên bản)."""

    seed: int
    preprocessing: PreprocessingConfig
    backbone_name: str
    max_length: int
    truncation: str
    symmetry_mode: str
    output_dir: str
    best_model_dir: str
    data_dir: str
    epochs: int
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    fp16: bool
    gradient_checkpointing: bool
    bidirectional_augment: bool
    label_smoothing: float
    eval_per_epoch: int
    selection_metric: str
    dataloader_seed_offset: int
    type_loss_weights: dict[str, float] = field(default_factory=dict)
    fit_temperature: bool = True
    threshold_min: float = 0.35
    threshold_max: float = 0.65
    eval_batch_size: int = 32
    reports_dir: str = "reports/lan1_v2"


def load_v2_config(path: str | Path) -> V2Config:
    """Đọc và kiểm tra tính hợp lệ của file YAML cấu hình v2."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    model_raw = raw["model"]
    train_raw = raw["training"]
    cal_raw = raw["calibration"]
    eval_raw = raw["evaluation"]
    truncation = str(model_raw["truncation"])
    symmetry = str(model_raw["symmetry_mode"])
    if truncation not in VALID_TRUNCATION_STRATEGIES:
        raise ValueError(f"truncation không hợp lệ: {truncation!r}")
    if symmetry not in VALID_SYMMETRY_MODES:
        raise ValueError(f"symmetry_mode không hợp lệ: {symmetry!r}")
    return V2Config(
        seed=int(raw["seed"]),
        preprocessing=PreprocessingConfig(**raw["preprocessing"]),
        backbone_name=str(model_raw["backbone_name"]),
        max_length=int(model_raw["max_length"]),
        truncation=truncation,
        symmetry_mode=symmetry,
        output_dir=str(model_raw["output_dir"]),
        best_model_dir=str(model_raw["best_model_dir"]),
        data_dir=str(raw["data"]["data_dir"]),
        epochs=int(train_raw["epochs"]),
        batch_size=int(train_raw["batch_size"]),
        grad_accum_steps=int(train_raw["grad_accum_steps"]),
        learning_rate=float(train_raw["learning_rate"]),
        warmup_ratio=float(train_raw["warmup_ratio"]),
        weight_decay=float(train_raw["weight_decay"]),
        fp16=bool(train_raw["fp16"]),
        gradient_checkpointing=bool(train_raw["gradient_checkpointing"]),
        bidirectional_augment=bool(train_raw["bidirectional_augment"]),
        label_smoothing=float(train_raw["label_smoothing"]),
        eval_per_epoch=int(train_raw["eval_per_epoch"]),
        selection_metric=str(train_raw["selection_metric"]),
        dataloader_seed_offset=int(train_raw["dataloader_seed_offset"]),
        type_loss_weights={
            str(k): float(v) for k, v in (train_raw.get("type_loss_weights") or {}).items()
        },
        fit_temperature=bool(cal_raw["fit_temperature"]),
        threshold_min=float(cal_raw["threshold_min"]),
        threshold_max=float(cal_raw["threshold_max"]),
        eval_batch_size=int(eval_raw["batch_size"]),
        reports_dir=str(eval_raw["reports_dir"]),
    )


@dataclass(frozen=True)
class WeightedPairSample:
    """Một cặp câu đã tiền xử lý kèm nhãn, nhóm dữ liệu và trọng số loss."""

    sample_id: str
    raw_a: str
    raw_b: str
    text_a: str
    text_b: str
    label: int
    item_type: str
    weight: float
    jac_score: float | None = None
    bleu_score: float | None = None


class WeightedPairDataset(Dataset[WeightedPairSample]):
    """Dataset PyTorch hỗ trợ sample weight theo nhóm dữ liệu."""

    def __init__(self, samples: list[WeightedPairSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> WeightedPairSample:
        return self.samples[idx]


def set_seed(seed: int) -> None:
    """Cố định seed cho Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(
    path: Path,
    preprocessor: TextPreprocessor,
    *,
    bidirectional_augment: bool = False,
    type_loss_weights: dict[str, float] | None = None,
) -> list[WeightedPairSample]:
    """Đọc một tập JSON (train/dev/test), giữ nguyên metadata type và gán weight."""
    raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    weights_map = type_loss_weights or {}
    samples: list[WeightedPairSample] = []
    for idx, item in enumerate(raw_items):
        raw_a = str(item["sentence1"])
        raw_b = str(item["sentence2"])
        proc_a = preprocessor.process(raw_a)
        proc_b = preprocessor.process(raw_b)
        if not proc_a or not proc_b:
            continue
        label = int(item["label"])
        item_type = str(item.get("type", "unknown"))
        weight = float(weights_map.get(item_type, 1.0))
        sample_id = str(item.get("id", f"{path.stem}_{idx}"))
        jac = item.get("jac_score")
        bleu = item.get("bleu_score")
        samples.append(
            WeightedPairSample(
                sample_id=sample_id,
                raw_a=raw_a,
                raw_b=raw_b,
                text_a=proc_a,
                text_b=proc_b,
                label=label,
                item_type=item_type,
                weight=weight,
                jac_score=float(jac) if jac is not None else None,
                bleu_score=float(bleu) if bleu is not None else None,
            )
        )
        if bidirectional_augment and proc_a != proc_b:
            samples.append(
                WeightedPairSample(
                    sample_id=f"{sample_id}__rev",
                    raw_a=raw_b,
                    raw_b=raw_a,
                    text_a=proc_b,
                    text_b=proc_a,
                    label=label,
                    item_type=item_type,
                    weight=weight,
                    jac_score=float(jac) if jac is not None else None,
                    bleu_score=float(bleu) if bleu is not None else None,
                )
            )
    return samples


def forward_symmetric_logits(
    model: Any,
    tokenizer: Any,
    preprocessor: TextPreprocessor,
    samples: list[WeightedPairSample],
    cfg: V2Config,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính raw logits theo symmetry_mode, trả về (logits_ab, logits_ba, identical_mask)."""
    ce = PhoBERTCrossEncoder(
        model=model,
        tokenizer=tokenizer,
        preprocessor=preprocessor,
        max_length=cfg.max_length,
        truncation=cfg.truncation,
        symmetry_mode=cfg.symmetry_mode,
        temperature=1.0,
        threshold=0.5,
        stage=1,
        model_name=cfg.backbone_name,
        device=device,
        fp16=cfg.fp16,
    )
    n = len(samples)
    identical_mask = np.zeros(n, dtype=bool)
    non_idx: list[int] = []
    for i, s in enumerate(samples):
        if s.text_a == s.text_b:
            identical_mask[i] = True
        else:
            non_idx.append(i)

    logits_ab = np.zeros((n, 2), dtype=np.float32)
    logits_ba = np.zeros((n, 2), dtype=np.float32)

    if cfg.symmetry_mode == "canonical_sort":
        pairs = [
            (samples[i].text_a, samples[i].text_b)
            if samples[i].text_a <= samples[i].text_b
            else (samples[i].text_b, samples[i].text_a)
            for i in non_idx
        ]
        raw = ce.predict_logits(pairs, batch_size=cfg.eval_batch_size, preprocess=False)
        for k, orig_i in enumerate(non_idx):
            logits_ab[orig_i] = raw[k]
            logits_ba[orig_i] = raw[k]
    else:
        pairs_fb: list[tuple[str, str]] = []
        for i in non_idx:
            pairs_fb.append((samples[i].text_a, samples[i].text_b))
            pairs_fb.append((samples[i].text_b, samples[i].text_a))
        raw = ce.predict_logits(pairs_fb, batch_size=cfg.eval_batch_size, preprocess=False)
        for k, orig_i in enumerate(non_idx):
            logits_ab[orig_i] = raw[2 * k]
            logits_ba[orig_i] = raw[2 * k + 1]

    return logits_ab, logits_ba, identical_mask


def combine_probs(
    logits_ab: np.ndarray,
    logits_ba: np.ndarray,
    identical_mask: np.ndarray,
    symmetry_mode: str,
    temperature: float,
) -> np.ndarray:
    """Chuyển logits thành xác suất khớp hoàn toàn với PhoBERTCrossEncoder.predict."""
    if symmetry_mode == "canonical_sort":
        probs = logits_to_probs(logits_ab, temperature=temperature)
    else:
        p_ab = logits_to_probs(logits_ab, temperature=temperature)
        p_ba = logits_to_probs(logits_ba, temperature=temperature)
        probs = (0.5 * (p_ab + p_ba)).astype(np.float32)
    probs[identical_mask] = 1.0
    return probs


def fit_temperature_consistent(
    logits_ab: np.ndarray,
    logits_ba: np.ndarray,
    identical_mask: np.ndarray,
    labels: np.ndarray,
    symmetry_mode: str,
) -> float:
    """Fit nhiệt độ T tối ưu NLL trên dev theo đúng công thức kết hợp của symmetry_mode."""
    mask = ~identical_mask
    if not np.any(mask) or np.unique(labels[mask]).size < 2:
        return 1.0
    if symmetry_mode == "canonical_sort":
        return fit_temperature(logits_ab[mask], labels[mask])

    y = labels[mask]
    lab = logits_ab[mask]
    lba = logits_ba[mask]
    eps = 1e-12

    def _nll(log_t: float) -> float:
        t = math.exp(log_t)
        p = 0.5 * (
            np.asarray(logits_to_probs(lab, temperature=t), dtype=np.float64)
            + np.asarray(logits_to_probs(lba, temperature=t), dtype=np.float64)
        )
        p = np.clip(p, eps, 1.0 - eps)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
    fitted = float(math.exp(res.x))
    return fitted if math.isfinite(fitted) and fitted > 0.0 else 1.0


def find_bounded_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    min_thr: float = 0.35,
    max_thr: float = 0.65,
) -> tuple[float, float]:
    """Tìm ngưỡng tối ưu F1 trong vùng an toàn [min_thr, max_thr] (hòa F1 ưu tiên gần 0.5)."""
    candidates = np.unique(
        np.concatenate([np.linspace(min_thr, max_thr, 121), [0.5], probs])
    )
    candidates = candidates[(candidates >= min_thr) & (candidates <= max_thr)]
    best_f1 = -1.0
    best_thr = 0.5
    for thr in candidates:
        preds = (probs >= thr).astype(np.int64)
        score = float(f1_score(labels, preds, zero_division=0))
        if score > best_f1 + 1e-12:
            best_f1 = score
            best_thr = float(thr)
        elif abs(score - best_f1) <= 1e-12 and abs(float(thr) - 0.5) < abs(best_thr - 0.5):
            best_thr = float(thr)
    return best_thr, best_f1


def build_eval_report(
    samples: list[WeightedPairSample],
    probs: np.ndarray,
    raw_probs: np.ndarray,
    threshold: float,
    temperature: float,
    train_norm_sents: set[str],
) -> dict[str, Any]:
    """Tổng hợp đầy đủ metric, calibration, type_breakdown và seen/unseen."""
    labels = np.array([s.label for s in samples], dtype=np.int64)
    preds = (probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(labels, preds, labels=[0, 1]).ravel()]

    metrics = {
        "n_samples": len(samples),
        "threshold": float(threshold),
        "temperature": float(temperature),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "calibration_before_ts": {
            "nll": float(log_loss(labels, np.clip(raw_probs, 1e-7, 1 - 1e-7))),
            "brier": float(brier_score_loss(labels, raw_probs)),
            "ece": compute_ece(raw_probs, labels),
        },
        "calibration_after_ts": {
            "nll": float(log_loss(labels, np.clip(probs, 1e-7, 1 - 1e-7))),
            "brier": float(brier_score_loss(labels, probs)),
            "ece": compute_ece(probs, labels),
        },
    }

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    errors: list[dict[str, Any]] = []
    unseen_flags: list[bool] = []
    for s, prob, pred in zip(samples, probs.tolist(), preds.tolist(), strict=True):
        na = _MULTISPACE_RE.sub(" ", s.raw_a.strip().lower())
        nb = _MULTISPACE_RE.sub(" ", s.raw_b.strip().lower())
        unseen_flags.append(na not in train_norm_sents and nb not in train_norm_sents)
        rec = {
            "id": s.sample_id,
            "sentence1": s.raw_a,
            "sentence2": s.raw_b,
            "label": s.label,
            "pred": pred,
            "score": round(float(prob), 6),
            "type": s.item_type,
            "jac_score": s.jac_score,
            "bleu_score": s.bleu_score,
            "outcome": (
                "TP" if s.label == 1 and pred == 1
                else "TN" if s.label == 0 and pred == 0
                else "FP" if s.label == 0 and pred == 1
                else "FN"
            ),
        }
        by_type[s.item_type].append(rec)
        if pred != s.label:
            errors.append(rec)

    type_breakdown: dict[str, Any] = {}
    for t, recs in sorted(by_type.items()):
        n_total = len(recs)
        n_correct = sum(1 for r in recs if r["label"] == r["pred"])
        scores_arr = np.array([r["score"] for r in recs], dtype=np.float64)
        type_breakdown[t] = {
            "label": recs[0]["label"],
            "total": n_total,
            "correct": n_correct,
            "wrong": n_total - n_correct,
            "accuracy": round(n_correct / n_total, 6) if n_total else 0.0,
            "mean_score": round(float(np.mean(scores_arr)), 6),
            "median_score": round(float(np.median(scores_arr)), 6),
        }

    unseen_mask = np.array(unseen_flags, dtype=bool)
    seen_mask = ~unseen_mask
    split_unseen = {}
    for key, mask in [("unseen", unseen_mask), ("seen", seen_mask)]:
        if np.any(mask):
            y_sub, p_sub, pr_sub = labels[mask], preds[mask], probs[mask]
            split_unseen[key] = {
                "n_samples": int(np.sum(mask)),
                "accuracy": float(accuracy_score(y_sub, p_sub)),
                "f1": float(f1_score(y_sub, p_sub, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_sub, pr_sub)) if np.unique(y_sub).size > 1 else None,
            }

    return {
        "metrics": metrics,
        "type_breakdown": type_breakdown,
        "seen_vs_unseen": split_unseen,
        "error_counts_by_type": dict(Counter(e["type"] for e in errors)),
        "false_positives": sorted(
            [e for e in errors if e["outcome"] == "FP"], key=lambda x: x["score"], reverse=True
        ),
        "false_negatives": sorted(
            [e for e in errors if e["outcome"] == "FN"], key=lambda x: x["score"]
        ),
    }


def train_and_evaluate(cfg: V2Config) -> dict[str, Any]:
    """Huấn luyện Cross-Encoder v2 và đánh giá đầy đủ trên dev & test."""
    t_start = time.perf_counter()
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(cfg.fp16 and device == "cuda")

    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    data_dir = Path(cfg.data_dir)
    train_samples = load_split(
        data_dir / "train.json",
        preprocessor,
        bidirectional_augment=cfg.bidirectional_augment,
        type_loss_weights=cfg.type_loss_weights,
    )
    dev_samples = load_split(data_dir / "dev.json", preprocessor)
    test_samples = load_split(data_dir / "test.json", preprocessor)

    print(
        f"Thiết bị: {device} (fp16={use_fp16}, grad_ckpt={cfg.gradient_checkpointing}) | "
        f"Train={len(train_samples)} | Dev={len(dev_samples)} | Test={len(test_samples)} | "
        f"label_smoothing={cfg.label_smoothing} | type_weights={cfg.type_loss_weights}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.backbone_name, num_labels=2)
    if device == "cuda" and cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    def _collate(batch: list[WeightedPairSample]) -> dict[str, torch.Tensor]:
        encoded = tokenizer(
            [s.text_a for s in batch],
            [s.text_b for s in batch],
            padding=True,
            truncation=cfg.truncation,
            max_length=cfg.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([s.label for s in batch], dtype=torch.long)
        encoded["weights"] = torch.tensor([s.weight for s in batch], dtype=torch.float32)
        return encoded

    loader_gen = torch.Generator()
    loader_gen.manual_seed(cfg.seed + cfg.dataloader_seed_offset)
    train_loader = DataLoader(
        WeightedPairDataset(train_samples),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=loader_gen,
        collate_fn=_collate,
    )

    grad_accum = cfg.grad_accum_steps
    total_optim_steps = math.ceil(len(train_loader) / grad_accum) * cfg.epochs
    warmup_steps = int(total_optim_steps * cfg.warmup_ratio)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=cfg.learning_rate, foreach=False)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optim_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    dev_labels = np.array([s.label for s in dev_samples], dtype=np.int64)
    best_primary = -1.0
    best_tie_f1 = -1.0
    best_checkpoint_tag = ""
    best_saved = False
    best_dir = Path(cfg.best_model_dir)
    if best_dir.exists():
        shutil.rmtree(best_dir)
    history: list[dict[str, Any]] = []

    n_batches = len(train_loader)
    eval_points = sorted(
        {
            max(1, min(n_batches, round(n_batches * k / cfg.eval_per_epoch)))
            for k in range(1, cfg.eval_per_epoch + 1)
        }
    )

    def _run_dev_eval(epoch: int, step: int, avg_train_loss: float) -> None:
        nonlocal best_primary, best_tie_f1, best_checkpoint_tag, best_saved
        if device == "cuda":
            torch.cuda.empty_cache()
        lab, lba, id_mask = forward_symmetric_logits(
            model, tokenizer, preprocessor, dev_samples, cfg, device
        )
        probs = combine_probs(lab, lba, id_mask, cfg.symmetry_mode, temperature=1.0)
        preds_05 = (probs >= 0.5).astype(np.int64)
        dev_acc = float(accuracy_score(dev_labels, preds_05))
        dev_f1 = float(f1_score(dev_labels, preds_05, zero_division=0))
        dev_prec = float(precision_score(dev_labels, preds_05, zero_division=0))
        dev_rec = float(recall_score(dev_labels, preds_05, zero_division=0))
        dev_auc = float(roc_auc_score(dev_labels, probs))
        dev_prauc = float(average_precision_score(dev_labels, probs))
        dev_nll = float(log_loss(dev_labels, np.clip(probs, 1e-7, 1 - 1e-7)))

        tag = f"ep{epoch}_step{step}"
        rec = {
            "tag": tag,
            "epoch": epoch,
            "step_in_epoch": step,
            "epoch_progress": round(epoch - 1 + step / n_batches, 3),
            "train_loss": round(avg_train_loss, 6),
            "dev_acc_05": round(dev_acc, 6),
            "dev_f1_05": round(dev_f1, 6),
            "dev_prec_05": round(dev_prec, 6),
            "dev_rec_05": round(dev_rec, 6),
            "dev_roc_auc": round(dev_auc, 6),
            "dev_pr_auc": round(dev_prauc, 6),
            "dev_nll_raw": round(dev_nll, 6),
        }
        history.append(rec)
        print(
            f"  [Eval {tag}] loss={avg_train_loss:.4f} | "
            f"dev_AUC={dev_auc:.4f} | dev_F1@0.5={dev_f1:.4f} (P={dev_prec:.4f}, R={dev_rec:.4f})",
            flush=True,
        )

        primary = dev_auc if cfg.selection_metric == "roc_auc" else dev_f1
        improved = (primary > best_primary + 1e-12) or (
            abs(primary - best_primary) <= 1e-12 and dev_f1 > best_tie_f1
        )
        if improved:
            best_primary = primary
            best_tie_f1 = dev_f1
            best_checkpoint_tag = tag
            ce_best_snap = PhoBERTCrossEncoder(
                model=model,
                tokenizer=tokenizer,
                preprocessor=preprocessor,
                max_length=cfg.max_length,
                truncation=cfg.truncation,
                symmetry_mode=cfg.symmetry_mode,
                temperature=1.0,
                threshold=0.5,
                stage=1,
                model_name=cfg.backbone_name,
                device=device,
                fp16=use_fp16,
            )
            ce_best_snap.save_artifacts(best_dir, model_name=cfg.backbone_name)
            best_saved = True
            print(
                f"    -> Best mới ({tag}: {cfg.selection_metric}={primary:.4f}, F1@0.5={dev_f1:.4f}) — đã lưu vào {best_dir}",
                flush=True,
            )
        if device == "cuda":
            torch.cuda.empty_cache()
        model.train()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.perf_counter()
        print(f"Bắt đầu Epoch {epoch}/{cfg.epochs} (batches={n_batches})...", flush=True)

        for step, batch in enumerate(train_loader, start=1):
            weights = batch.pop("weights").to(device)
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(**inputs).logits
                per_sample = F.cross_entropy(
                    logits,
                    labels,
                    label_smoothing=cfg.label_smoothing,
                    reduction="none",
                )
                raw_loss = (per_sample * weights).sum() / weights.sum().clamp_min(1e-8)
                loss = raw_loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(raw_loss.item())

            if step % grad_accum == 0 or step == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % 200 == 0:
                print(
                    f"  [Epoch {epoch}/{cfg.epochs}] step={step}/{n_batches} "
                    f"train_loss={running_loss / step:.4f}",
                    flush=True,
                )

            if step in eval_points:
                _run_dev_eval(epoch, step, running_loss / step)

        print(f"Xong Epoch {epoch} trong {time.perf_counter() - ep_t0:.1f}s", flush=True)

    if not best_saved:
        raise RuntimeError("Không lưu được checkpoint nào sau khi huấn luyện.")

    train_elapsed = time.perf_counter() - t_start

    del optimizer, scheduler, scaler, model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Nạp lại best model từ đĩa và hiệu chỉnh trên dev
    ce_best = PhoBERTCrossEncoder.load(
        best_dir,
        preprocessor,
        expected_max_length=cfg.max_length,
        expected_truncation=cfg.truncation,
        expected_symmetry_mode=cfg.symmetry_mode,
        device=device,
        fp16=use_fp16,
    )

    t_eval_start = time.perf_counter()
    dev_ab, dev_ba, dev_id = forward_symmetric_logits(
        ce_best.model, ce_best.tokenizer, preprocessor, dev_samples, cfg, device
    )
    test_ab, test_ba, test_id = forward_symmetric_logits(
        ce_best.model, ce_best.tokenizer, preprocessor, test_samples, cfg, device
    )

    temperature = (
        fit_temperature_consistent(dev_ab, dev_ba, dev_id, dev_labels, cfg.symmetry_mode)
        if cfg.fit_temperature
        else 1.0
    )
    dev_raw = combine_probs(dev_ab, dev_ba, dev_id, cfg.symmetry_mode, temperature=1.0)
    dev_cal = combine_probs(dev_ab, dev_ba, dev_id, cfg.symmetry_mode, temperature=temperature)
    test_raw = combine_probs(test_ab, test_ba, test_id, cfg.symmetry_mode, temperature=1.0)
    test_cal = combine_probs(test_ab, test_ba, test_id, cfg.symmetry_mode, temperature=temperature)

    bounded_thr, bounded_dev_f1 = find_bounded_threshold(
        dev_cal, dev_labels, min_thr=cfg.threshold_min, max_thr=cfg.threshold_max
    )

    ce_best.temperature = float(temperature)
    ce_best.threshold = float(bounded_thr)
    metadata = ce_best.save_metadata(best_dir, model_name=cfg.backbone_name)

    train_norm_sents = {
        _MULTISPACE_RE.sub(" ", s.raw_a.strip().lower()) for s in train_samples
    } | {_MULTISPACE_RE.sub(" ", s.raw_b.strip().lower()) for s in train_samples}

    dev_eval_bounded = build_eval_report(
        dev_samples, dev_cal, dev_raw, bounded_thr, temperature, train_norm_sents
    )
    test_eval_bounded = build_eval_report(
        test_samples, test_cal, test_raw, bounded_thr, temperature, train_norm_sents
    )
    test_eval_05 = build_eval_report(
        test_samples, test_cal, test_raw, 0.5, temperature, train_norm_sents
    )
    eval_elapsed = time.perf_counter() - t_eval_start

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "backbone_name": cfg.backbone_name,
        "data_dir": cfg.data_dir,
        "best_checkpoint_tag": best_checkpoint_tag,
        "selection_metric": cfg.selection_metric,
        "best_selection_score": round(best_primary, 6),
        "calibrated_temperature": float(temperature),
        "bounded_threshold": float(bounded_thr),
        "bounded_dev_f1": round(bounded_dev_f1, 6),
        "fingerprint": metadata.fingerprint,
        "train_elapsed_seconds": round(train_elapsed, 2),
        "eval_elapsed_seconds": round(eval_elapsed, 2),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (reports_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    eval_payload = {
        "model_name": cfg.backbone_name,
        "checkpoint_dir": cfg.best_model_dir,
        "summary": summary,
        "dev": dev_eval_bounded,
        "test": test_eval_bounded,
        "test_at_05": test_eval_05,
    }
    (reports_dir / "viepaws_v2_eval_results.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    tm = test_eval_bounded["metrics"]
    cm = tm["confusion_matrix"]
    print(
        f"\n=== HOÀN TẤT V2 (train={train_elapsed/60:.1f}m, eval={eval_elapsed:.1f}s) ==="
    )
    print(
        f"Best={best_checkpoint_tag} | T={temperature:.4f} | thr={bounded_thr:.4f} "
        f"(giới hạn [{cfg.threshold_min}, {cfg.threshold_max}])"
    )
    print(
        f"Test@{bounded_thr:.4f}: Acc={tm['accuracy']:.4f} | P={tm['precision']:.4f} | "
        f"R={tm['recall']:.4f} | F1={tm['f1']:.4f} | AUC={tm['roc_auc']:.4f} | "
        f"ECE={tm['calibration_after_ts']['ece']:.4f} | TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}"
    )
    tm05 = test_eval_05["metrics"]
    print(
        f"Test@0.5000: Acc={tm05['accuracy']:.4f} | P={tm05['precision']:.4f} | "
        f"R={tm05['recall']:.4f} | F1={tm05['f1']:.4f}"
    )
    print("Phân rã theo type (test):")
    for t, info in test_eval_bounded["type_breakdown"].items():
        print(
            f"  - {t}: {info['correct']}/{info['total']} đúng ({info['accuracy']*100:.2f}%), sai {info['wrong']}"
        )
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện PhoBERT Cross-Encoder v2 kết hợp kinh nghiệm hai phiên bản."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cross_encoder_v2_config.yaml",
        help="Đường dẫn tới file cấu hình YAML v2.",
    )
    args = parser.parse_args()
    cfg = load_v2_config(args.config)
    train_and_evaluate(cfg)


if __name__ == "__main__":
    main()
