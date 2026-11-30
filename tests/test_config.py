from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from src.config import (
    AppConfig,
    CrossEncoderAppConfig,
    CrossEncoderRuntimeConfig,
    load_config,
    load_cross_encoder_config,
    load_cross_encoder_runtime_config,
)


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


@pytest.mark.parametrize("bad_seed", [None, "42", 3.14, True, False])
def test_load_config_rejects_invalid_or_boolean_seed(tmp_path: Path, bad_seed: Any) -> None:
    raw = _base_config_dict()
    if bad_seed is None:
        del raw["seed"]
    else:
        raw["seed"] = bad_seed
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="seed"):
        load_config(cfg_path)


def test_load_config_rejects_non_mapping_yaml_root(tmp_path: Path) -> None:
    cfg_path = tmp_path / "list.yaml"
    cfg_path.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        load_config(cfg_path)


@pytest.mark.parametrize(
    "missing_section",
    ["dataset", "preprocessing", "model", "training", "evaluation", "indexing"],
)
def test_load_config_rejects_missing_section(tmp_path: Path, missing_section: str) -> None:
    raw = _base_config_dict()
    del raw[missing_section]
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match=missing_section):
        load_config(cfg_path)


@pytest.mark.parametrize(
    ("section", "field", "bad_value", "pattern"),
    [
        ("dataset", "hard_negatives_per_positive", -1, "hard_negatives_per_positive"),
        ("dataset", "eval_negatives_per_positive", 0, "eval_negatives_per_positive"),
        ("dataset", "bm25_top_k", 0, "bm25_top_k"),
        ("dataset", "bm25_skip_top_n", -1, "bm25_skip_top_n"),
        ("model", "backbone_name", "   ", "backbone_name"),
        ("training", "epochs", 0, "epochs"),
        ("training", "batch_size", 0, "batch_size"),
        ("training", "mini_batch_size", 0, "mini_batch_size"),
        ("training", "learning_rate", 0.0, "learning_rate"),
        ("training", "warmup_ratio", -0.1, "warmup_ratio"),
        ("training", "warmup_ratio", 1.5, "warmup_ratio"),
        ("training", "eval_steps", 0, "eval_steps"),
        ("training", "save_total_limit", 0, "save_total_limit"),
        ("evaluation", "batch_size", 0, "evaluation.batch_size"),
        ("evaluation", "retrieval_ks", [], "retrieval_ks"),
        ("evaluation", "retrieval_ks", [1, 0, 5], "retrieval_ks"),
        ("evaluation", "error_sample_size", -1, "error_sample_size"),
        ("indexing", "default_top_k", 0, "default_top_k"),
    ],
)
def test_load_config_rejects_invalid_field_values(
    tmp_path: Path, section: str, field: str, bad_value: Any, pattern: str
) -> None:
    raw = _base_config_dict()
    raw[section][field] = bad_value
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match=pattern):
        load_config(cfg_path)


@pytest.mark.parametrize(("top_k", "skip_n"), [(10, 10), (10, 15)])
def test_load_config_rejects_bm25_skip_greater_or_equal_top_k(
    tmp_path: Path, top_k: int, skip_n: int
) -> None:
    raw = _base_config_dict()
    raw["dataset"]["bm25_top_k"] = top_k
    raw["dataset"]["bm25_skip_top_n"] = skip_n
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="bm25_skip_top_n"):
        load_config(cfg_path)


def _base_cross_encoder_dict() -> dict[str, Any]:
    return {
        "seed": 42,
        "preprocessing": {
            "use_word_segmentation": True,
            "lowercase": False,
            "prefix": "",
            "tokenizer_backend": "pyvi",
        },
        "model": {
            "backbone_name": "vinai/phobert-base-v2",
            "max_length": 256,
            "truncation": "longest_first",
            "symmetry_mode": "canonical_sort",
            "output_dir": "artifacts/cross_encoder",
            "stage1_dir": "artifacts/cross_encoder/stage1",
            "best_model_dir": "artifacts/cross_encoder/best",
        },
        "data": {
            "viepaws_dir": "data/ViePAWS",
            "hard_pairs_path": "data/hard_pairs.json",
            "viqp_processed_dir": "data/processed",
            "viqp_train_max_pairs": 0,
        },
        "training": {
            "stage1": {
                "epochs": 4,
                "batch_size": 16,
                "grad_accum_steps": 2,
                "learning_rate": 2.0e-5,
                "warmup_ratio": 0.1,
                "weight_decay": 0.01,
                "fp16": True,
                "bf16": False,
                "bidirectional_augment": True,
                "save_total_limit": 2,
                "logging_steps": 50,
            }
        },
        "evaluation": {
            "batch_size": 32,
            "reports_dir": "reports",
            "fit_temperature": True,
        },
        "serving": {
            "candidate_k": 30,
            "use_as_reranker": True,
        },
    }


def test_load_project_cross_encoder_config_successfully() -> None:
    cfg = load_cross_encoder_config("configs/cross_encoder_config.yaml")

    assert isinstance(cfg, CrossEncoderAppConfig)
    assert cfg.seed == 42
    assert cfg.preprocessing.tokenizer_backend == "pyvi"
    assert cfg.preprocessing.lowercase is False
    assert cfg.model.backbone_name == "vinai/phobert-base-v2"
    assert cfg.model.max_length == 256
    assert cfg.model.truncation == "longest_first"
    assert cfg.model.symmetry_mode == "canonical_sort"
    assert cfg.training.stage1.bidirectional_augment is True
    assert cfg.serving.candidate_k >= 20


@pytest.mark.parametrize(
    ("section", "field", "bad_value", "pattern"),
    [
        ("model", "max_length", 0, "max_length"),
        ("model", "max_length", 512, "max_length"),
        ("model", "truncation", "invalid_trunc", "truncation"),
        ("model", "symmetry_mode", "none", "symmetry_mode"),
        ("data", "viqp_train_max_pairs", -1, "viqp_train_max_pairs"),
        ("evaluation", "batch_size", 0, "evaluation.batch_size"),
        ("serving", "candidate_k", 0, "candidate_k"),
    ],
)
def test_load_cross_encoder_config_rejects_invalid_values(
    tmp_path: Path, section: str, field: str, bad_value: Any, pattern: str
) -> None:
    raw = _base_cross_encoder_dict()
    raw[section][field] = bad_value
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match=pattern):
        load_cross_encoder_config(cfg_path)


def test_load_cross_encoder_config_rejects_invalid_stage1_training(tmp_path: Path) -> None:
    raw = _base_cross_encoder_dict()
    raw["training"]["stage1"]["fp16"] = True
    raw["training"]["stage1"]["bf16"] = True
    cfg_path = _write_yaml(tmp_path, raw)

    with pytest.raises(ValueError, match="bf16"):
        load_cross_encoder_config(cfg_path)


def test_load_cross_encoder_runtime_config_supports_v1_and_v2() -> None:
    v1_cfg = load_cross_encoder_runtime_config("configs/cross_encoder_config.yaml")
    assert isinstance(v1_cfg, CrossEncoderRuntimeConfig)
    assert v1_cfg.symmetry_mode == "canonical_sort"
    assert v1_cfg.best_model_dir == "artifacts/cross_encoder/best"

    v2_cfg = load_cross_encoder_runtime_config("configs/cross_encoder_v2_config.yaml")
    assert isinstance(v2_cfg, CrossEncoderRuntimeConfig)
    assert v2_cfg.symmetry_mode == "bidirectional_avg"
    assert v2_cfg.best_model_dir == "artifacts/cross_encoder/lan1_v2/best"
    assert v2_cfg.fp16 is True
