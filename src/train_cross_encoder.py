from __future__ import annotations

import argparse
import gc
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.chat_dataset import (
    PairExample,
    augment_bidirectional,
    build_stage2_training_pairs,
    load_chat_pairs_jsonl,
    load_viepaws_datasets,
    load_vilexnorm_split,
    sample_viqp_stage1_pairs,
)
from src.config import (
    CrossEncoderAppConfig,
    CrossEncoderStage2TrainingConfig,
    CrossEncoderStageTrainingConfig,
    load_cross_encoder_config,
)
from src.cross_encoder import PhoBERTCrossEncoder, fit_temperature, logits_to_probs
from src.eval_cross_encoder import (
    evaluate_stage1_dev,
    find_best_threshold_f1,
    find_best_threshold_stage2,
)
from src.preprocessing import TextPreprocessor


class CrossEncoderPairDataset(Dataset[tuple[str, str, int]]):
    """Dataset yielding preprocessed (sentence1, sentence2, label) tuples."""

    def __init__(self, pairs: Sequence[PairExample]) -> None:
        self._items = [(p.sentence1, p.sentence2, int(p.label)) for p in pairs]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> tuple[str, str, int]:
        return self._items[index]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_stage1_training_pairs(
    cfg: CrossEncoderAppConfig,
    preprocessor: TextPreprocessor,
) -> tuple[list[PairExample], list[PairExample]]:
    """Build deterministic Stage 1 train & dev pairs from ViePAWS (+ optional ViQP)."""
    viepaws = load_viepaws_datasets(cfg.data.viepaws_dir, preprocessor)
    train_items = list(viepaws["train"])
    dev_items = list(viepaws["dev"])
    test_items = list(viepaws["test"])

    if cfg.data.viqp_train_max_pairs > 0:
        forbidden = {
            s
            for item in (*dev_items, *test_items)
            for s in (item.raw_sentence1, item.raw_sentence2)
        }
        viqp_pairs = sample_viqp_stage1_pairs(
            cfg.data.viqp_processed_dir,
            preprocessor,
            max_pairs=cfg.data.viqp_train_max_pairs,
            seed=cfg.seed,
            forbidden_clean_sentences=forbidden,
        )
        train_items.extend(viqp_pairs)

    if cfg.training.stage1.bidirectional_augment:
        train_items = augment_bidirectional(train_items)

    return train_items, dev_items


def _symmetric_dev_logits(
    cross_encoder: PhoBERTCrossEncoder,
    dev_items: Sequence[PairExample],
    batch_size: int,
) -> np.ndarray:
    pairs = [(item.sentence1, item.sentence2) for item in dev_items]
    if cross_encoder.symmetry_mode == "canonical_sort":
        ordered = [(a, b) if a <= b else (b, a) for a, b in pairs]
        return cross_encoder.predict_logits(ordered, batch_size=batch_size, preprocess=False)

    fwd = cross_encoder.predict_logits(pairs, batch_size=batch_size, preprocess=False)
    bwd = cross_encoder.predict_logits(
        [(b, a) for a, b in pairs], batch_size=batch_size, preprocess=False
    )
    return 0.5 * (fwd + bwd)


def train_stage1(
    config_path: str | Path,
    *,
    use_word_segmentation_override: bool | None = None,
    epochs_override: int | None = None,
    output_dir_override: str | Path | None = None,
    device_override: str | None = None,
    model_factory: Callable[[str], Any] | None = None,
    tokenizer_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Fine-tune PhoBERT cross-encoder on Stage 1 standard-Vietnamese data."""
    cfg = load_cross_encoder_config(config_path)
    if use_word_segmentation_override is not None:
        cfg = replace(
            cfg,
            preprocessing=replace(
                cfg.preprocessing,
                use_word_segmentation=use_word_segmentation_override,
            ),
        )
    if epochs_override is not None:
        cfg = replace(
            cfg,
            training=replace(
                cfg.training,
                stage1=replace(cfg.training.stage1, epochs=epochs_override),
            ),
        )

    _set_seed(cfg.seed)
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    train_items, dev_items = build_stage1_training_pairs(cfg, preprocessor)
    if not train_items or not dev_items:
        raise ValueError("Stage 1 train and dev datasets must both be non-empty.")

    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()

    tokenizer = (
        tokenizer_factory(cfg.model.backbone_name)
        if tokenizer_factory is not None
        else AutoTokenizer.from_pretrained(cfg.model.backbone_name)
    )
    model = (
        model_factory(cfg.model.backbone_name)
        if model_factory is not None
        else AutoModelForSequenceClassification.from_pretrained(
            cfg.model.backbone_name, num_labels=2
        )
    )

    device = device_override or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    stage_cfg = cfg.training.stage1
    use_fp16 = bool(stage_cfg.fp16 and use_cuda)
    save_dir = Path(output_dir_override) if output_dir_override else Path(cfg.model.best_model_dir)
    stage1_dir = Path(cfg.model.stage1_dir) if output_dir_override is None else save_dir

    best_epoch, best_dev_f1, best_threshold = _run_training_loop(
        model=model,
        tokenizer=tokenizer,
        preprocessor=preprocessor,
        cfg=cfg,
        stage_cfg=stage_cfg,
        train_items=train_items,
        dev_items=dev_items,
        stage=1,
        stage_dir=stage1_dir,
        save_dir=save_dir,
        select_by_stage2=False,
        device_override=device,
    )
    dev_labels = np.asarray([item.label for item in dev_items], dtype=np.int64)

    # Fit temperature scaling on the best saved checkpoint using dev ViePAWS logits
    if model_factory is None and tokenizer_factory is None:
        model.to("cpu")
        del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        best_ce = PhoBERTCrossEncoder.load(
            stage1_dir,
            preprocessor=preprocessor,
            expected_max_length=cfg.model.max_length,
            expected_truncation=cfg.model.truncation,
            expected_symmetry_mode=cfg.model.symmetry_mode,
            device=device,
            fp16=use_fp16,
        )
    else:
        best_ce = PhoBERTCrossEncoder(
            model=model,
            tokenizer=tokenizer,
            preprocessor=preprocessor,
            max_length=cfg.model.max_length,
            truncation=cfg.model.truncation,
            symmetry_mode=cfg.model.symmetry_mode,
            temperature=1.0,
            threshold=best_threshold,
            stage=1,
            model_name=cfg.model.backbone_name,
            device=device,
            fp16=use_fp16,
        )

    final_dev_logits = _symmetric_dev_logits(
        best_ce, dev_items, batch_size=cfg.evaluation.batch_size
    )
    temperature = (
        fit_temperature(final_dev_logits, dev_labels) if cfg.evaluation.fit_temperature else 1.0
    )
    cal_probs = logits_to_probs(final_dev_logits, temperature=temperature)
    cal_threshold, cal_f1 = find_best_threshold_f1(cal_probs, dev_labels)

    best_ce.temperature = temperature
    best_ce.threshold = cal_threshold
    best_ce.save_metadata(stage1_dir)
    if save_dir != stage1_dir:
        best_ce.save_metadata(save_dir)

    if model_factory is None and tokenizer_factory is None:
        best_ce.model.to("cpu")
        del best_ce
        gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "stage": 1,
        "segmenter": preprocessor.segmenter_name,
        "use_word_segmentation": cfg.preprocessing.use_word_segmentation,
        "train_size": len(train_items),
        "dev_size": len(dev_items),
        "best_epoch": best_epoch,
        "best_dev_f1_raw": best_dev_f1,
        "best_dev_f1_calibrated": cal_f1,
        "temperature": temperature,
        "threshold": cal_threshold,
        "checkpoint_dir": str(save_dir),
    }


def _run_training_loop(
    *,
    model: Any,
    tokenizer: Any,
    preprocessor: TextPreprocessor,
    cfg: CrossEncoderAppConfig,
    stage_cfg: CrossEncoderStageTrainingConfig | CrossEncoderStage2TrainingConfig,
    train_items: Sequence[PairExample],
    dev_items: Sequence[PairExample],
    stage: int,
    stage_dir: Path,
    save_dir: Path,
    select_by_stage2: bool = False,
    device_override: str | None = None,
) -> tuple[int, float, float]:
    """Shared training loop with gradient accumulation, AMP, and dev checkpoint selection."""
    device = device_override or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    use_fp16 = bool(stage_cfg.fp16 and use_cuda)
    use_bf16 = bool(stage_cfg.bf16 and use_cuda)
    model.to(device)

    def _collate_fn(batch: Sequence[tuple[str, str, int]]) -> dict[str, torch.Tensor]:
        left = [item[0] for item in batch]
        right = [item[1] for item in batch]
        labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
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

    generator = torch.Generator()
    generator.manual_seed(cfg.seed + stage)
    train_loader = DataLoader(
        CrossEncoderPairDataset(train_items),
        batch_size=stage_cfg.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=_collate_fn,
    )

    no_decay = ("bias", "LayerNorm.weight")
    grouped_params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": stage_cfg.weight_decay,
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
    optimizer = torch.optim.AdamW(grouped_params, lr=stage_cfg.learning_rate)
    steps_per_epoch = max(
        1, (len(train_loader) + stage_cfg.grad_accum_steps - 1) // stage_cfg.grad_accum_steps
    )
    total_steps = steps_per_epoch * stage_cfg.epochs
    warmup_steps = int(total_steps * stage_cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    dev_labels = np.asarray([item.label for item in dev_items], dtype=np.int64)
    best_epoch = 1
    best_score = -1.0
    best_threshold = 0.5

    for epoch in range(1, stage_cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            batch_on_dev = {k: v.to(device) for k, v in batch.items()}
            if use_fp16 or use_bf16:
                amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
                with torch.autocast("cuda", dtype=amp_dtype):
                    outputs = model(**batch_on_dev)
                    loss = outputs.loss / stage_cfg.grad_accum_steps
            else:
                outputs = model(**batch_on_dev)
                loss = outputs.loss / stage_cfg.grad_accum_steps

            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            is_update = (step_idx % stage_cfg.grad_accum_steps == 0) or (
                step_idx == len(train_loader)
            )
            if is_update:
                if use_fp16:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ce_eval = PhoBERTCrossEncoder(
            model=model,
            tokenizer=tokenizer,
            preprocessor=preprocessor,
            max_length=cfg.model.max_length,
            truncation=cfg.model.truncation,
            symmetry_mode=cfg.model.symmetry_mode,
            temperature=1.0,
            threshold=0.5,
            stage=stage,
            model_name=cfg.model.backbone_name,
            device=device,
            fp16=use_fp16,
        )
        dev_logits = _symmetric_dev_logits(ce_eval, dev_items, batch_size=cfg.evaluation.batch_size)
        dev_probs = logits_to_probs(dev_logits, temperature=1.0)
        if select_by_stage2:
            thr, m2 = find_best_threshold_stage2(
                dev_probs, dev_labels, max_fpr=cfg.evaluation.stage2_max_fpr
            )
            score = m2.f1
        else:
            thr, score = find_best_threshold_f1(dev_probs, dev_labels)
        print(
            f"[Stage {stage} Epoch {epoch}/{stage_cfg.epochs}] seg={preprocessor.segmenter_name} "
            f"dev_f1={score:.4f} thr={thr:.4f}",
            flush=True,
        )

        improved = (score > best_score + 1e-12) or (
            abs(score - best_score) <= 1e-12 and thr > best_threshold
        )
        if improved:
            best_epoch = epoch
            best_score = score
            best_threshold = thr
            ce_eval.threshold = best_threshold
            ce_eval.save_artifacts(stage_dir)
            if save_dir != stage_dir:
                ce_eval.save_artifacts(save_dir)

    return best_epoch, best_score, best_threshold


def train_stage2(
    config_path: str | Path,
    *,
    init_checkpoint: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    device_override: str | None = None,
    model_factory: Callable[[str], Any] | None = None,
    tokenizer_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Fine-tune from Stage 1 checkpoint onto balanced ViLexNorm + chat negatives."""
    cfg = load_cross_encoder_config(config_path)
    _set_seed(cfg.seed)
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)

    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()

    viepaws = load_viepaws_datasets(cfg.data.viepaws_dir, preprocessor)
    vilex_train_pos, vilex_stats = load_vilexnorm_split(
        Path(cfg.data.vilexnorm_dir) / "train.csv", preprocessor
    )
    chat_dev = load_chat_pairs_jsonl(Path(cfg.data.chat_pairs_dir) / "dev.jsonl", preprocessor)

    stage2_cfg = cfg.training.stage2
    train_items, mix_stats = build_stage2_training_pairs(
        viepaws_train=viepaws["train"],
        vilexnorm_train_pos=vilex_train_pos,
        preprocessor=preprocessor,
        chat_ratio=stage2_cfg.chat_mix_ratio,
        drop_diacritics_rate=stage2_cfg.drop_diacritics_rate,
        bidirectional=stage2_cfg.bidirectional_augment,
        seed=cfg.seed,
    )

    init_dir = Path(init_checkpoint) if init_checkpoint else Path(cfg.model.stage1_dir)
    if model_factory is not None and tokenizer_factory is not None:
        tokenizer = tokenizer_factory(cfg.model.backbone_name)
        model = model_factory(cfg.model.backbone_name)
    else:
        if not init_dir.is_dir():
            raise FileNotFoundError(
                f"Stage 1 checkpoint not found for Stage 2 initialization: {init_dir}"
            )
        stage1_ce = PhoBERTCrossEncoder.load(
            init_dir,
            preprocessor=preprocessor,
            expected_max_length=cfg.model.max_length,
            expected_truncation=cfg.model.truncation,
            expected_symmetry_mode=cfg.model.symmetry_mode,
        )
        model = stage1_ce.model
        tokenizer = stage1_ce.tokenizer

    stage2_dir = (
        Path(output_dir_override) if output_dir_override else Path(cfg.model.output_dir) / "stage2"
    )
    best_dir = Path(output_dir_override) if output_dir_override else Path(cfg.model.best_model_dir)

    device = device_override or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    use_fp16 = bool(stage2_cfg.fp16 and use_cuda)

    best_epoch, best_chat_f1, _ = _run_training_loop(
        model=model,
        tokenizer=tokenizer,
        preprocessor=preprocessor,
        cfg=cfg,
        stage_cfg=stage2_cfg,
        train_items=train_items,
        dev_items=chat_dev,
        stage=2,
        stage_dir=stage2_dir,
        save_dir=best_dir,
        select_by_stage2=True,
        device_override=device,
    )
    if model_factory is None and tokenizer_factory is None:
        model.to("cpu")
        del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        best_ce = PhoBERTCrossEncoder.load(
            stage2_dir,
            preprocessor=preprocessor,
            expected_max_length=cfg.model.max_length,
            expected_truncation=cfg.model.truncation,
            expected_symmetry_mode=cfg.model.symmetry_mode,
            device=device,
            fp16=use_fp16,
        )
    else:
        best_ce = PhoBERTCrossEncoder(
            model=model,
            tokenizer=tokenizer,
            preprocessor=preprocessor,
            max_length=cfg.model.max_length,
            truncation=cfg.model.truncation,
            symmetry_mode=cfg.model.symmetry_mode,
            temperature=1.0,
            threshold=0.5,
            stage=2,
            model_name=cfg.model.backbone_name,
            device=device,
            fp16=use_fp16,
        )

    cal_items = [*chat_dev, *viepaws["dev"]]
    cal_labels = np.asarray([item.label for item in cal_items], dtype=np.int64)
    cal_logits = _symmetric_dev_logits(best_ce, cal_items, batch_size=cfg.evaluation.batch_size)
    temperature = fit_temperature(cal_logits, cal_labels) if cfg.evaluation.fit_temperature else 1.0

    chat_logits = _symmetric_dev_logits(best_ce, chat_dev, batch_size=cfg.evaluation.batch_size)
    chat_probs = logits_to_probs(chat_logits, temperature=temperature)
    chat_labels = np.asarray([item.label for item in chat_dev], dtype=np.int64)
    cal_threshold, cal_metrics = find_best_threshold_stage2(
        chat_probs, chat_labels, max_fpr=cfg.evaluation.stage2_max_fpr
    )

    best_ce.temperature = temperature
    best_ce.threshold = cal_threshold
    best_ce.save_metadata(stage2_dir)
    if best_dir != stage2_dir:
        best_ce.save_metadata(best_dir)

    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "stage": 2,
        "segmenter": preprocessor.segmenter_name,
        "vilexnorm_filter": {
            "original_count": vilex_stats.original_count,
            "filtered_count": vilex_stats.filtered_count,
        },
        "mix_stats": mix_stats,
        "best_epoch": best_epoch,
        "best_dev_chat_f1_raw": best_chat_f1,
        "dev_chat_f1": cal_metrics.f1,
        "dev_chat_recall": cal_metrics.recall,
        "dev_chat_fpr": cal_metrics.fpr,
        "temperature": temperature,
        "threshold": cal_threshold,
        "checkpoint_dir": str(stage2_dir),
    }


def run_word_segmentation_ablation(
    config_path: str | Path,
    *,
    epochs: int = 1,
    device_override: str | None = None,
    model_factory: Callable[[str], Any] | None = None,
    tokenizer_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Compare use_word_segmentation=True vs False on ViePAWS dev and hard pairs."""
    cfg = load_cross_encoder_config(config_path)
    out_root = Path(cfg.model.output_dir) / "ablation"
    results: dict[str, Any] = {}

    for label, use_seg in (("with_segmentation", True), ("without_segmentation", False)):
        ckpt_dir = out_root / label
        summary = train_stage1(
            config_path,
            use_word_segmentation_override=use_seg,
            epochs_override=epochs,
            output_dir_override=ckpt_dir,
            device_override=device_override,
            model_factory=model_factory,
            tokenizer_factory=tokenizer_factory,
        )
        ab_cfg = replace(
            cfg,
            preprocessing=replace(cfg.preprocessing, use_word_segmentation=use_seg),
        )
        prep = TextPreprocessor.from_config(ab_cfg.preprocessing)
        if model_factory is None and tokenizer_factory is None:
            ce = PhoBERTCrossEncoder.load(ckpt_dir, preprocessor=prep)
            dev_eval = evaluate_stage1_dev(ce, ab_cfg, write_reports=False)
            ce.model.to("cpu")
            del ce
        else:
            dev_eval = {"dev_viepaws": {"f1": summary["best_dev_f1_calibrated"]}}
        results[label] = {"summary": summary, "dev_eval": dev_eval}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    reports_dir = Path(cfg.evaluation.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "cross_encoder_word_seg_ablation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with_m = results["with_segmentation"]["dev_eval"]["dev_viepaws"]
    without_m = results["without_segmentation"]["dev_eval"]["dev_viepaws"]
    md_lines = [
        "# Ablation Tách từ Tiếng Việt (Giai đoạn 1 — Dev ViePAWS)",
        "",
        "| Cấu hình | Segmenter | Dev F1 | Precision | Recall | FPR |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
        f"| Có tách từ | `{results['with_segmentation']['summary']['segmenter']}` "
        f"| {with_m.get('f1', 0.0):.4f} | {with_m.get('precision', 0.0):.4f} "
        f"| {with_m.get('recall', 0.0):.4f} | {with_m.get('fpr', 0.0):.4f} |",
        f"| Không tách từ | `{results['without_segmentation']['summary']['segmenter']}` "
        f"| {without_m.get('f1', 0.0):.4f} | {without_m.get('precision', 0.0):.4f} "
        f"| {without_m.get('recall', 0.0):.4f} | {without_m.get('fpr', 0.0):.4f} |",
    ]
    (reports_dir / "cross_encoder_word_seg_ablation.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train PhoBERT Cross-Encoder (Stage 1).")
    parser.add_argument(
        "--config",
        default="configs/cross_encoder_config.yaml",
        help="Path to cross-encoder YAML config.",
    )
    parser.add_argument(
        "--stage", type=int, default=1, choices=[1, 2], help="Training stage (1 or 2)."
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run fast word-segmentation ablation (with vs without) on dev.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument(
        "--no-word-segmentation",
        action="store_true",
        help="Disable word segmentation for this training run.",
    )
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Optional Stage 1 checkpoint path for Stage 2 initialization.",
    )
    args = parser.parse_args(argv)

    if args.stage == 2:
        summary = train_stage2(args.config, init_checkpoint=args.init_checkpoint)
        print("Stage 2 training complete:", json.dumps(summary, ensure_ascii=False))
        return

    if args.ablation:
        res = run_word_segmentation_ablation(args.config, epochs=args.epochs or 1)
        print("Word-segmentation ablation complete:", json.dumps(res, ensure_ascii=False))
        return

    seg_override = False if args.no_word_segmentation else None
    summary = train_stage1(
        args.config,
        use_word_segmentation_override=seg_override,
        epochs_override=args.epochs,
    )
    print("Stage 1 training complete:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
