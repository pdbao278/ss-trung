from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_TOKENIZER_BACKENDS = frozenset({"auto", "pyvi", "underthesea"})
VALID_TRUNCATION_STRATEGIES = frozenset(
    {"longest_first", "only_first", "only_second", "do_not_truncate"}
)
VALID_SYMMETRY_MODES = frozenset({"canonical_sort", "bidirectional_avg"})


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


@dataclass(frozen=True)
class CrossEncoderModelConfig:
    """Configuration for the PhoBERT cross-encoder v2 model and artifacts."""

    backbone_name: str
    max_length: int
    truncation: str
    symmetry_mode: str
    output_dir: str
    stage1_dir: str
    best_model_dir: str

    def __post_init__(self) -> None:
        if not self.backbone_name.strip():
            raise ValueError("backbone_name must be a non-empty string")
        if self.max_length <= 0 or self.max_length > 256:
            raise ValueError(f"max_length must be in [1, 256], got {self.max_length}")
        if self.truncation not in VALID_TRUNCATION_STRATEGIES:
            raise ValueError(
                f"truncation must be one of {sorted(VALID_TRUNCATION_STRATEGIES)}, "
                f"got {self.truncation!r}"
            )
        if self.symmetry_mode not in VALID_SYMMETRY_MODES:
            raise ValueError(
                f"symmetry_mode must be one of {sorted(VALID_SYMMETRY_MODES)}, "
                f"got {self.symmetry_mode!r}"
            )


@dataclass(frozen=True)
class CrossEncoderDataConfig:
    """Configuration for Stage 1 & Stage 2 PhoBERT cross-encoder datasets."""

    viepaws_dir: str
    hard_pairs_path: str
    viqp_processed_dir: str
    viqp_train_max_pairs: int = 0
    vilexnorm_dir: str = "data/ViLexNorm"
    chat_pairs_dir: str = "data/chat_pairs"

    def __post_init__(self) -> None:
        if self.viqp_train_max_pairs < 0:
            raise ValueError(f"viqp_train_max_pairs must be >= 0, got {self.viqp_train_max_pairs}")


@dataclass(frozen=True)
class CrossEncoderStageTrainingConfig:
    """Training hyperparameters for a cross-encoder fine-tuning stage."""

    epochs: int
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    fp16: bool
    bf16: bool
    bidirectional_augment: bool
    save_total_limit: int
    logging_steps: int = 50

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.grad_accum_steps <= 0:
            raise ValueError(f"grad_accum_steps must be > 0, got {self.grad_accum_steps}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if not (0.0 <= self.warmup_ratio <= 1.0):
            raise ValueError(f"warmup_ratio must be in [0, 1], got {self.warmup_ratio}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.bf16 and self.fp16:
            raise ValueError("Cannot enable both bf16 and fp16 simultaneously")
        if self.save_total_limit <= 0:
            raise ValueError(f"save_total_limit must be > 0, got {self.save_total_limit}")
        if self.logging_steps <= 0:
            raise ValueError(f"logging_steps must be > 0, got {self.logging_steps}")


@dataclass(frozen=True)
class CrossEncoderStage2TrainingConfig:
    """Training hyperparameters for Stage 2 controlled chat/teencode fine-tuning."""

    epochs: int = 3
    batch_size: int = 4
    grad_accum_steps: int = 8
    learning_rate: float = 1.0e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    fp16: bool = True
    bf16: bool = False
    bidirectional_augment: bool = True
    chat_mix_ratio: float = 0.25
    drop_diacritics_rate: float = 0.15
    save_total_limit: int = 2
    logging_steps: int = 50

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"stage2.epochs must be > 0, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"stage2.batch_size must be > 0, got {self.batch_size}")
        if self.grad_accum_steps <= 0:
            raise ValueError(f"stage2.grad_accum_steps must be > 0, got {self.grad_accum_steps}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"stage2.learning_rate must be > 0, got {self.learning_rate}")
        if not (0.0 <= self.warmup_ratio <= 1.0):
            raise ValueError(f"stage2.warmup_ratio must be in [0, 1], got {self.warmup_ratio}")
        if self.weight_decay < 0.0:
            raise ValueError(f"stage2.weight_decay must be >= 0, got {self.weight_decay}")
        if self.bf16 and self.fp16:
            raise ValueError("Cannot enable both bf16 and fp16 simultaneously in stage2")
        if not (0.0 < self.chat_mix_ratio <= 0.5):
            raise ValueError(
                f"stage2.chat_mix_ratio must be in (0, 0.5], got {self.chat_mix_ratio}"
            )
        if not (0.0 <= self.drop_diacritics_rate <= 0.5):
            raise ValueError(
                f"stage2.drop_diacritics_rate must be in [0, 0.5], got {self.drop_diacritics_rate}"
            )


@dataclass(frozen=True)
class CrossEncoderTrainingConfig:
    """Wrapper holding stage-specific cross-encoder training settings."""

    stage1: CrossEncoderStageTrainingConfig
    stage2: CrossEncoderStage2TrainingConfig = CrossEncoderStage2TrainingConfig()


@dataclass(frozen=True)
class CrossEncoderEvalConfig:
    """Evaluation & calibration settings for PhoBERT cross-encoder."""

    batch_size: int
    reports_dir: str
    fit_temperature: bool = True
    stage2_max_fpr: float = 0.10
    stage2_min_recall: float = 0.90

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"evaluation.batch_size must be > 0, got {self.batch_size}")
        if not (0.0 < self.stage2_max_fpr <= 1.0):
            raise ValueError(f"stage2_max_fpr must be in (0, 1], got {self.stage2_max_fpr}")
        if not (0.0 <= self.stage2_min_recall <= 1.0):
            raise ValueError(f"stage2_min_recall must be in [0, 1], got {self.stage2_min_recall}")


@dataclass(frozen=True)
class CrossEncoderServingConfig:
    """Serving settings for PhoBERT cross-encoder API integration."""

    candidate_k: int = 30
    use_as_reranker: bool = True

    def __post_init__(self) -> None:
        if self.candidate_k <= 0:
            raise ValueError(f"candidate_k must be > 0, got {self.candidate_k}")


@dataclass(frozen=True)
class CrossEncoderAppConfig:
    """Top-level configuration for PhoBERT cross-encoder v2."""

    seed: int
    preprocessing: PreprocessingConfig
    model: CrossEncoderModelConfig
    data: CrossEncoderDataConfig
    training: CrossEncoderTrainingConfig
    evaluation: CrossEncoderEvalConfig
    serving: CrossEncoderServingConfig


@dataclass(frozen=True)
class CrossEncoderRuntimeConfig:
    """Normalized runtime settings needed to load a v1 or v2 cross-encoder checkpoint."""

    preprocessing: PreprocessingConfig
    best_model_dir: str
    max_length: int
    truncation: str
    symmetry_mode: str
    fp16: bool


def load_cross_encoder_runtime_config(path: str | Path) -> CrossEncoderRuntimeConfig:
    """Load serving/inference settings from either a v1 or v2 cross-encoder YAML config."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")

    training_raw = _require_section(raw, "training")
    if "stage1" in training_raw:
        v1_cfg = load_cross_encoder_config(cfg_path)
        return CrossEncoderRuntimeConfig(
            preprocessing=v1_cfg.preprocessing,
            best_model_dir=v1_cfg.model.best_model_dir,
            max_length=v1_cfg.model.max_length,
            truncation=v1_cfg.model.truncation,
            symmetry_mode=v1_cfg.model.symmetry_mode,
            fp16=v1_cfg.training.stage1.fp16,
        )

    preprocessing = PreprocessingConfig(**_require_section(raw, "preprocessing"))
    model_raw = _require_section(raw, "model")
    max_length = int(model_raw["max_length"])
    truncation = str(model_raw["truncation"])
    symmetry_mode = str(model_raw["symmetry_mode"])
    best_model_dir = str(model_raw["best_model_dir"])
    if max_length <= 0 or max_length > 256:
        raise ValueError(f"max_length must be in [1, 256], got {max_length}")
    if truncation not in VALID_TRUNCATION_STRATEGIES:
        raise ValueError(
            f"truncation must be one of {sorted(VALID_TRUNCATION_STRATEGIES)}, got {truncation!r}"
        )
    if symmetry_mode not in VALID_SYMMETRY_MODES:
        raise ValueError(
            f"symmetry_mode must be one of {sorted(VALID_SYMMETRY_MODES)}, got {symmetry_mode!r}"
        )
    if not best_model_dir.strip():
        raise ValueError("best_model_dir must be a non-empty string")

    return CrossEncoderRuntimeConfig(
        preprocessing=preprocessing,
        best_model_dir=best_model_dir,
        max_length=max_length,
        truncation=truncation,
        symmetry_mode=symmetry_mode,
        fp16=bool(training_raw.get("fp16", False)),
    )


def load_cross_encoder_config(path: str | Path) -> CrossEncoderAppConfig:
    """Load and validate PhoBERT cross-encoder configuration from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    if "seed" not in raw or isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int):
        raise ValueError("Config must specify an integer 'seed'")

    training_raw = _require_section(raw, "training")
    stage1_raw = _require_section(training_raw, "stage1")
    stage2_raw = training_raw.get("stage2")
    stage2_cfg = (
        CrossEncoderStage2TrainingConfig(**stage2_raw)
        if isinstance(stage2_raw, dict)
        else CrossEncoderStage2TrainingConfig()
    )

    return CrossEncoderAppConfig(
        seed=raw["seed"],
        preprocessing=PreprocessingConfig(**_require_section(raw, "preprocessing")),
        model=CrossEncoderModelConfig(**_require_section(raw, "model")),
        data=CrossEncoderDataConfig(**_require_section(raw, "data")),
        training=CrossEncoderTrainingConfig(
            stage1=CrossEncoderStageTrainingConfig(**stage1_raw),
            stage2=stage2_cfg,
        ),
        evaluation=CrossEncoderEvalConfig(**_require_section(raw, "evaluation")),
        serving=CrossEncoderServingConfig(**_require_section(raw, "serving")),
    )
