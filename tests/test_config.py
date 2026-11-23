from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from src.config import AppConfig, load_config


def _write_yaml(tmp_path: Path, data: dict[str, Any]) -> Path:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return cfg_path


def _base_config_dict() -> dict[str, Any]:
    return {
        "seed": 42,
        "dataset": {
            "name": "SCM-LAB/ViQP",
            "source_column": "question",
            "target_column": "paraphrase",
            "val_ratio": 0.12,
            "hard_negatives_per_positive": 1,
            "eval_negatives_per_positive": 1,
            "eval_hard_negative_ratio": 0.5,
            "bm25_top_k": 20,
            "bm25_skip_top_n": 0,
            "processed_dir": "data/processed",
        },
        "preprocessing": {
            "use_word_segmentation": True,
            "lowercase": False,
            "prefix": "",
            "tokenizer_backend": "auto",
        },
        "model": {
            "backbone_name": "bkai-foundation-models/vietnamese-bi-encoder",
            "max_seq_length": 128,
            "output_dir": "artifacts/model",
            "best_model_dir": "artifacts/model/best",
        },
        "training": {
            "epochs": 3,
            "batch_size": 64,
            "mini_batch_size": 16,
            "learning_rate": 2e-5,
            "warmup_ratio": 0.1,
            "weight_decay": 0.01,
            "bf16": True,
            "fp16": False,
            "eval_steps": 200,
            "save_total_limit": 2,
        },
        "evaluation": {
            "batch_size": 64,
            "threshold_path": "artifacts/threshold.json",
            "reports_dir": "reports",
            "retrieval_ks": [1, 5, 10],
            "error_sample_size": 20,
        },
        "indexing": {
            "index_dir": "artifacts/faiss_index",
            "default_top_k": 5,
        },
    }


def test_load_project_train_config_successfully() -> None:
    cfg = load_config("configs/train_config.yaml")

    assert isinstance(cfg, AppConfig)
    assert cfg.seed == 42
    assert cfg.dataset.name == "SCM-LAB/ViQP"
    assert cfg.dataset.val_ratio == pytest.approx(0.12)
    assert cfg.preprocessing.use_word_segmentation is True
    assert cfg.model.backbone_name == "bkai-foundation-models/vietnamese-bi-encoder"
    assert cfg.model.max_seq_length == 128
    assert cfg.training.batch_size == 64
    assert cfg.training.mini_batch_size == 16
    assert cfg.training.bf16 is True
    assert cfg.evaluation.retrieval_ks == [1, 5, 10]
    assert cfg.indexing.default_top_k == 5


def test_load_config_accepts_path_object(tmp_path: Path) -> None:
    cfg_path = _write_yaml(tmp_path, _base_config_dict())
    cfg = load_config(cfg_path)
    assert cfg.seed == 42


def test_load_config_raises_file_not_found_for_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


@pytest.mark.parametrize("bad_ratio", [0.0, 1.0, -0.1, 1.5])
def test_load_config_rejects_invalid_val_ratio(tmp_path: Path, bad_ratio: float) -> None:
    raw = _base_config_dict()
    raw["dataset"]["val_ratio"] = bad_ratio
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="val_ratio"):
        load_config(cfg_path)


@pytest.mark.parametrize("bad_len", [0, -1, -128])
def test_load_config_rejects_non_positive_max_seq_length(tmp_path: Path, bad_len: int) -> None:
    raw = _base_config_dict()
    raw["model"]["max_seq_length"] = bad_len
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="max_seq_length"):
        load_config(cfg_path)


def test_load_config_rejects_mini_batch_larger_than_batch_size(tmp_path: Path) -> None:
    raw = _base_config_dict()
    raw["training"]["batch_size"] = 16
    raw["training"]["mini_batch_size"] = 32
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="mini_batch_size"):
        load_config(cfg_path)


def test_load_config_rejects_both_bf16_and_fp16_enabled(tmp_path: Path) -> None:
    raw = _base_config_dict()
    raw["training"]["bf16"] = True
    raw["training"]["fp16"] = True
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="bf16"):
        load_config(cfg_path)


@pytest.mark.parametrize("bad_ratio", [-0.01, 1.01])
def test_load_config_rejects_invalid_eval_hard_negative_ratio(
    tmp_path: Path, bad_ratio: float
) -> None:
    raw = _base_config_dict()
    raw["dataset"]["eval_hard_negative_ratio"] = bad_ratio
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="eval_hard_negative_ratio"):
        load_config(cfg_path)


def test_load_config_rejects_invalid_tokenizer_backend(tmp_path: Path) -> None:
    raw = _base_config_dict()
    raw["preprocessing"]["tokenizer_backend"] = "spacy_vi"
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="tokenizer_backend"):
        load_config(cfg_path)
