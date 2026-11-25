from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.evaluation import BinaryClassificationEvaluator
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import BatchSamplers

from src.config import AppConfig, load_config

_VAL_EVALUATOR_NAME = "viqp-val"


def prepare_train_dataset(train_df: pd.DataFrame) -> Dataset:
    """Validate and convert processed training dataframe into a Hugging Face Dataset."""
    if train_df.empty:
        raise ValueError("Training dataframe is empty.")

    required = {"anchor", "positive"}
    missing = required - set(train_df.columns)
    if missing:
        raise ValueError(f"Training dataframe missing required columns: {sorted(missing)}")

    cols = ["anchor", "positive"]
    if "negative" in train_df.columns:
        cols.append("negative")

    return Dataset.from_pandas(train_df[cols].reset_index(drop=True), preserve_index=False)


def build_val_evaluator(val_df: pd.DataFrame, batch_size: int) -> BinaryClassificationEvaluator:
    """Create a BinaryClassificationEvaluator for validation checkpoint selection."""
    required = {"question1", "question2", "label"}
    missing = required - set(val_df.columns)
    if missing:
        raise ValueError(f"Validation dataframe missing required columns: {sorted(missing)}")

    return BinaryClassificationEvaluator(
        sentences1=val_df["question1"].tolist(),
        sentences2=val_df["question2"].tolist(),
        labels=[int(x) for x in val_df["label"].tolist()],
        name=_VAL_EVALUATOR_NAME,
        batch_size=batch_size,
        show_progress_bar=False,
        write_csv=False,
        similarity_fn_names=["cosine"],
    )


def build_training_arguments(
    cfg: AppConfig,
    use_cuda: bool,
    output_dir_override: Path | None = None,
) -> SentenceTransformerTrainingArguments:
    """Build SentenceTransformerTrainingArguments tuned for 6 GB VRAM when CUDA is available."""
    output_dir = str(output_dir_override or cfg.model.output_dir)
    use_bf16 = bool(cfg.training.bf16 and use_cuda)
    use_fp16 = bool(cfg.training.fp16 and use_cuda)

    return SentenceTransformerTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.training.epochs,
        per_device_train_batch_size=cfg.training.batch_size,
        per_device_eval_batch_size=cfg.evaluation.batch_size,
        learning_rate=cfg.training.learning_rate,
        warmup_ratio=cfg.training.warmup_ratio,
        weight_decay=cfg.training.weight_decay,
        bf16=use_bf16,
        fp16=use_fp16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="steps",
        eval_steps=cfg.training.eval_steps,
        save_strategy="steps",
        save_steps=cfg.training.eval_steps,
        save_total_limit=cfg.training.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model=f"eval_{_VAL_EVALUATOR_NAME}_cosine_ap",
        greater_is_better=True,
        logging_steps=50,
        seed=cfg.seed,
        data_seed=cfg.seed,
        save_only_model=True,
    )


def build_loss(
    model: SentenceTransformer,
    mini_batch_size: int,
) -> CachedMultipleNegativesRankingLoss:
    """Create CachedMultipleNegativesRankingLoss to support large batch sizes in 6 GB VRAM."""
    return CachedMultipleNegativesRankingLoss(
        model=model,
        mini_batch_size=mini_batch_size,
    )


def train_sbert(config_path: str | Path) -> Path:
    """Fine-tune Sentence-BERT on processed ViQP triplets and save the best model."""
    import torch

    cfg = load_config(config_path)
    processed_dir = Path(cfg.dataset.processed_dir)
    train_df = pd.read_parquet(processed_dir / "train_triplets.parquet")
    val_df = pd.read_parquet(processed_dir / "val_pairs.parquet")

    train_dataset = prepare_train_dataset(train_df)
    val_evaluator = build_val_evaluator(val_df, batch_size=cfg.evaluation.batch_size)

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    model = SentenceTransformer(cfg.model.backbone_name, device=device)
    model.max_seq_length = cfg.model.max_seq_length

    loss = build_loss(model, mini_batch_size=cfg.training.mini_batch_size)
    args = build_training_arguments(cfg, use_cuda=use_cuda)

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        loss=loss,
        evaluator=val_evaluator,
    )
    trainer.train()

    best_dir = Path(cfg.model.best_model_dir)
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(best_dir))

    if use_cuda:
        torch.cuda.empty_cache()

    return best_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Sentence-BERT on ViQP triplets.")
    parser.add_argument(
        "--config",
        default="configs/train_config.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    best_dir = train_sbert(args.config)
    print(f"Training complete. Best model saved to: {best_dir}")


if __name__ == "__main__":
    main()
