from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import load_config
from src.train_sbert import (
    build_training_arguments,
    build_val_evaluator,
    prepare_train_dataset,
)


def test_prepare_train_dataset_keeps_triplet_columns_and_drops_metadata() -> None:
    df = pd.DataFrame(
        {
            "anchor": ["a1", "a2"],
            "positive": ["p1", "p2"],
            "negative": ["n1", "n2"],
            "raw_anchor": ["ra1", "ra2"],
            "raw_positive": ["rp1", "rp2"],
            "raw_negative": ["rn1", "rn2"],
            "cluster_id": [0, 1],
        }
    )

    ds = prepare_train_dataset(df)
    assert ds.column_names == ["anchor", "positive", "negative"]
    assert len(ds) == 2


def test_prepare_train_dataset_handles_pair_only_dataframe() -> None:
    df = pd.DataFrame(
        {
            "anchor": ["a1"],
            "positive": ["p1"],
            "raw_anchor": ["ra1"],
            "raw_positive": ["rp1"],
        }
    )

    ds = prepare_train_dataset(df)
    assert ds.column_names == ["anchor", "positive"]
    assert len(ds) == 1


def test_prepare_train_dataset_raises_on_empty_or_missing_columns() -> None:
    with pytest.raises(ValueError, match="empty"):
        prepare_train_dataset(pd.DataFrame({"anchor": [], "positive": []}))

    with pytest.raises(ValueError, match="missing required"):
        prepare_train_dataset(pd.DataFrame({"anchor": ["a1"]}))


def test_build_val_evaluator_configures_sentences_and_labels() -> None:
    val_df = pd.DataFrame(
        {
            "question1": ["q1", "q2"],
            "question2": ["p1", "p2"],
            "label": [1, 0],
        }
    )

    evaluator = build_val_evaluator(val_df, batch_size=16)
    assert evaluator.name == "viqp-val"
    assert evaluator.sentences1 == ["q1", "q2"]
    assert evaluator.sentences2 == ["p1", "p2"]
    assert evaluator.labels == [1, 0]
    assert evaluator.batch_size == 16


def test_build_training_arguments_respects_config_and_cuda_flag(tmp_path: Path) -> None:
    cfg = load_config("configs/train_config.yaml")

    args_gpu = build_training_arguments(cfg, use_cuda=True, output_dir_override=tmp_path / "gpu")
    assert args_gpu.per_device_train_batch_size == cfg.training.batch_size
    assert args_gpu.num_train_epochs == cfg.training.epochs
    assert args_gpu.learning_rate == pytest.approx(cfg.training.learning_rate)
    assert args_gpu.bf16 is True
    assert args_gpu.fp16 is False
    assert args_gpu.load_best_model_at_end is True
    assert args_gpu.seed == cfg.seed

    args_cpu = build_training_arguments(cfg, use_cuda=False, output_dir_override=tmp_path / "cpu")
    assert args_cpu.bf16 is False
    assert args_cpu.fp16 is False
    assert args_cpu.warmup_steps == pytest.approx(cfg.training.warmup_ratio)


def test_build_val_evaluator_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing required"):
        build_val_evaluator(pd.DataFrame({"question1": ["a"], "label": [1]}), batch_size=8)
