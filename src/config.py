from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_TOKENIZER_BACKENDS = frozenset({"auto", "pyvi", "underthesea"})


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for loading and constructing the ViQP dataset."""

    name: str
    source_column: str
    target_column: str
    val_ratio: float
    hard_negatives_per_positive: int
    eval_negatives_per_positive: int
    eval_hard_negative_ratio: float
    bm25_top_k: int
    bm25_skip_top_n: int
    processed_dir: str

    def __post_init__(self) -> None:
        if not (0.0 < self.val_ratio < 1.0):
            raise ValueError(f"val_ratio must be in (0, 1), got {self.val_ratio}")
        if self.hard_negatives_per_positive < 0:
            raise ValueError(
                f"hard_negatives_per_positive must be >= 0, got {self.hard_negatives_per_positive}"
            )
        if self.eval_negatives_per_positive < 1:
            raise ValueError(
                f"eval_negatives_per_positive must be >= 1, got {self.eval_negatives_per_positive}"
            )
        if not (0.0 <= self.eval_hard_negative_ratio <= 1.0):
            raise ValueError(
                f"eval_hard_negative_ratio must be in [0, 1], got {self.eval_hard_negative_ratio}"
            )
        if self.bm25_top_k < 1:
            raise ValueError(f"bm25_top_k must be >= 1, got {self.bm25_top_k}")
        if self.bm25_skip_top_n < 0 or self.bm25_skip_top_n >= self.bm25_top_k:
            raise ValueError(
                f"bm25_skip_top_n must be in [0, bm25_top_k={self.bm25_top_k}), "
                f"got {self.bm25_skip_top_n}"
            )


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for Vietnamese text normalization and segmentation."""

    use_word_segmentation: bool
    lowercase: bool
    prefix: str
    tokenizer_backend: str

    def __post_init__(self) -> None:
        if self.tokenizer_backend not in VALID_TOKENIZER_BACKENDS:
            raise ValueError(
                f"tokenizer_backend must be one of {sorted(VALID_TOKENIZER_BACKENDS)}, "
                f"got {self.tokenizer_backend!r}"
            )


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the Sentence-BERT backbone and model artifacts."""

    backbone_name: str
    max_seq_length: int
    output_dir: str
    best_model_dir: str

    def __post_init__(self) -> None:
        if not self.backbone_name.strip():
            raise ValueError("backbone_name must be a non-empty string")
        if self.max_seq_length <= 0:
            raise ValueError(f"max_seq_length must be > 0, got {self.max_seq_length}")


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for fine-tuning Sentence-BERT."""

    epochs: int
    batch_size: int
    mini_batch_size: int
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    bf16: bool
    fp16: bool
    eval_steps: int
    save_total_limit: int

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.mini_batch_size <= 0 or self.mini_batch_size > self.batch_size:
            raise ValueError(
                f"mini_batch_size must be in [1, batch_size={self.batch_size}], "
                f"got {self.mini_batch_size}"
            )
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if not (0.0 <= self.warmup_ratio <= 1.0):
            raise ValueError(f"warmup_ratio must be in [0, 1], got {self.warmup_ratio}")
        if self.bf16 and self.fp16:
            raise ValueError("Cannot enable both bf16 and fp16 simultaneously")
        if self.eval_steps <= 0:
            raise ValueError(f"eval_steps must be > 0, got {self.eval_steps}")
        if self.save_total_limit <= 0:
            raise ValueError(f"save_total_limit must be > 0, got {self.save_total_limit}")


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for pairwise and retrieval evaluation."""

    batch_size: int
    threshold_path: str
    reports_dir: str
    retrieval_ks: list[int]
    error_sample_size: int

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"evaluation.batch_size must be > 0, got {self.batch_size}")
        if not self.retrieval_ks or any(k <= 0 for k in self.retrieval_ks):
            raise ValueError(
                f"retrieval_ks must be a non-empty list of positive ints, got {self.retrieval_ks}"
            )
        if self.error_sample_size < 0:
            raise ValueError(f"error_sample_size must be >= 0, got {self.error_sample_size}")


@dataclass(frozen=True)
class IndexingConfig:
    """Configuration for FAISS vector indexing and search."""

    index_dir: str
    default_top_k: int

    def __post_init__(self) -> None:
        if self.default_top_k <= 0:
            raise ValueError(f"default_top_k must be > 0, got {self.default_top_k}")


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    seed: int
    dataset: DatasetConfig
    preprocessing: PreprocessingConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    indexing: IndexingConfig


def _require_section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    section = raw.get(key)
    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid config section: {key!r}")
    return section


def load_config(path: str | Path) -> AppConfig:
    """Load and validate application configuration from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")

    if "seed" not in raw or isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int):
        raise ValueError("Config must specify an integer 'seed'")

    return AppConfig(
        seed=raw["seed"],
        dataset=DatasetConfig(**_require_section(raw, "dataset")),
        preprocessing=PreprocessingConfig(**_require_section(raw, "preprocessing")),
        model=ModelConfig(**_require_section(raw, "model")),
        training=TrainingConfig(**_require_section(raw, "training")),
        evaluation=EvaluationConfig(**_require_section(raw, "evaluation")),
        indexing=IndexingConfig(**_require_section(raw, "indexing")),
    )
