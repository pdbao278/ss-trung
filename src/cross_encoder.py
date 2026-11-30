from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from src.config import VALID_SYMMETRY_MODES, VALID_TRUNCATION_STRATEGIES
from src.preprocessing import TextPreprocessor

_ARTIFACT_VERSION = 1
_WEIGHT_CANDIDATES = ("model.safetensors", "pytorch_model.bin")
_REQUIRED_META_FILES = ("config.json",)
_TOKENIZER_FILES = (
    "vocab.txt",
    "bpe.codes",
    "tokenizer_config.json",
    "added_tokens.json",
    "tokenizer.json",
    "special_tokens_map.json",
)


@dataclass(frozen=True)
class CrossEncoderMetadata:
    """Metadata and fingerprint bound to a saved PhoBERT cross-encoder checkpoint."""

    model_name: str
    stage: int
    max_length: int
    truncation: str
    symmetry_mode: str
    preprocess_config: dict[str, Any]
    segmenter: str
    temperature: float
    threshold: float
    fingerprint: str
    artifact_version: int = _ARTIFACT_VERSION


def _hash_file(digest: Any, path: Path, label: str) -> None:
    with path.open("rb") as stream:
        digest.update(label.encode("utf-8"))
        digest.update(hashlib.file_digest(stream, "sha256").digest())


def compute_cross_encoder_fingerprint(
    checkpoint_dir: str | Path,
    preprocessor: TextPreprocessor,
    *,
    max_length: int,
    truncation: str,
    symmetry_mode: str,
    stage: int,
) -> str:
    """Compute a SHA-256 fingerprint binding weights, tokenizer, and preprocessing."""
    ckpt = Path(checkpoint_dir)
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Cross-encoder checkpoint directory not found: {ckpt}")

    digest = hashlib.sha256()

    weight_path = next(
        (ckpt / name for name in _WEIGHT_CANDIDATES if (ckpt / name).is_file()), None
    )
    if weight_path is None:
        raise FileNotFoundError(
            f"Missing model weights ({', '.join(_WEIGHT_CANDIDATES)}) in {ckpt}"
        )
    _hash_file(digest, weight_path, weight_path.name)

    for name in _REQUIRED_META_FILES:
        file_path = ckpt / name
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing required model file {name!r} in {ckpt}")
        _hash_file(digest, file_path, name)

    found_tok = False
    for name in _TOKENIZER_FILES:
        file_path = ckpt / name
        if file_path.is_file():
            found_tok = True
            _hash_file(digest, file_path, name)
    if not found_tok:
        raise FileNotFoundError(f"Missing tokenizer files in {ckpt}")

    signature = {
        "artifact_version": _ARTIFACT_VERSION,
        "stage": int(stage),
        "max_length": int(max_length),
        "truncation": truncation,
        "symmetry_mode": symmetry_mode,
        "segmenter": preprocessor.segmenter_name,
        "preprocess_config": asdict(preprocessor.config),
        "examples": preprocessor.process_batch(
            ["Không thể không muốn đi chơi.", "Hạn nộp hồ sơ là ngày 15."]
        ),
    }
    digest.update(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert raw logits (shape (N, 2) or (N,)) into calibrated duplicate probabilities."""
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")

    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    if arr.ndim == 2 and arr.shape[1] == 2:
        scaled = arr / temp
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_vals = np.exp(scaled)
        probs = exp_vals[:, 1] / np.sum(exp_vals, axis=1)
        return probs.astype(np.float32)

    if arr.ndim == 1:
        z = arr / temp
        probs = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
        return probs.astype(np.float32)

    raise ValueError(f"Expected logits shape (N, 2) or (N,), got {arr.shape}")


def fit_temperature(
    logits: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
) -> float:
    """Fit a positive scalar temperature T minimizing validation negative log-likelihood."""
    arr = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.int64)
    if arr.shape[0] == 0 or arr.shape[0] != y_true.shape[0]:
        raise ValueError("logits and labels must be non-empty and have matching lengths.")
    if not np.isfinite(arr).all():
        raise ValueError("logits must contain only finite values.")
    if np.unique(y_true).size < 2:
        return 1.0

    eps = 1e-12

    def _nll(log_t: float) -> float:
        temp = math.exp(log_t)
        probs = np.asarray(logits_to_probs(arr, temperature=temp), dtype=np.float64)
        probs = np.clip(probs, eps, 1.0 - eps)
        loss = -(y_true * np.log(probs) + (1.0 - y_true) * np.log(1.0 - probs))
        return float(np.mean(loss))

    result = minimize_scalar(
        _nll,
        bounds=(math.log(min_temp), math.log(max_temp)),
        method="bounded",
    )
    fitted = float(math.exp(result.x))
    return fitted if math.isfinite(fitted) and fitted > 0.0 else 1.0


class PhoBERTCrossEncoder:
    """PhoBERT cross-encoder with symmetric scoring, temperature scaling, and fingerprint."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        preprocessor: TextPreprocessor,
        max_length: int = 256,
        truncation: str = "longest_first",
        symmetry_mode: str = "canonical_sort",
        temperature: float = 1.0,
        threshold: float = 0.5,
        stage: int = 1,
        model_name: str = "vinai/phobert-base-v2",
        device: str | None = None,
        fp16: bool = False,
    ) -> None:
        if max_length <= 0 or max_length > 256:
            raise ValueError(f"max_length must be in [1, 256], got {max_length}")
        if truncation not in VALID_TRUNCATION_STRATEGIES:
            raise ValueError(f"Invalid truncation: {truncation!r}")
        if symmetry_mode not in VALID_SYMMETRY_MODES:
            raise ValueError(f"Invalid symmetry_mode: {symmetry_mode!r}")
        if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not math.isfinite(float(threshold)) or not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")

        import torch

        if device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device

        self.model = model
        self.tokenizer = tokenizer
        self.preprocessor = preprocessor
        self.max_length = int(max_length)
        self.truncation = truncation
        self.symmetry_mode = symmetry_mode
        self.temperature = float(temperature)
        self.threshold = float(threshold)
        self.stage = int(stage)
        self.model_name = model_name
        self.device = resolved_device
        self.fp16 = bool(fp16 and resolved_device.startswith("cuda"))

        self.model.to(self.device)
        self.model.eval()

    def _forward_logits(self, pairs: Sequence[tuple[str, str]], batch_size: int) -> np.ndarray:
        import torch

        if not pairs:
            return np.empty((0, 2), dtype=np.float32)

        batches: list[np.ndarray] = []
        use_autocast = self.fp16 and self.device.startswith("cuda")
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            left = [a for a, _ in chunk]
            right = [b for _, b in chunk]
            encoded = self.tokenizer(
                left,
                right,
                padding=True,
                truncation=self.truncation,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                if use_autocast:
                    with torch.autocast("cuda", dtype=torch.float16):
                        outputs = self.model(**encoded)
                else:
                    outputs = self.model(**encoded)
                logits = outputs.logits.detach().float().cpu().numpy()
            batches.append(logits)
        return np.concatenate(batches, axis=0).astype(np.float32)

    def predict_logits(
        self,
        pairs: Sequence[tuple[str, str]],
        batch_size: int = 32,
        *,
        preprocess: bool = True,
    ) -> np.ndarray:
        """Predict uncalibrated logits (N, 2) directly in the given pair order."""
        if not pairs:
            return np.empty((0, 2), dtype=np.float32)
        prepared = (
            [(self.preprocessor.process(a), self.preprocessor.process(b)) for a, b in pairs]
            if preprocess
            else list(pairs)
        )
        return self._forward_logits(prepared, batch_size=batch_size)

    def predict(
        self,
        pairs: Sequence[tuple[str, str]],
        batch_size: int = 32,
        *,
        preprocess: bool = True,
    ) -> np.ndarray:
        """Predict symmetric, temperature-calibrated duplicate probabilities in [0, 1]."""
        if not pairs:
            return np.empty(0, dtype=np.float32)

        scores = np.zeros(len(pairs), dtype=np.float32)
        non_identical_indices: list[int] = []
        non_identical_proc: list[tuple[str, str]] = []

        for idx, (raw_a, raw_b) in enumerate(pairs):
            clean_a = self.preprocessor.clean(raw_a)
            clean_b = self.preprocessor.clean(raw_b)
            if clean_a and clean_a == clean_b:
                scores[idx] = 1.0
                continue
            proc_a = self.preprocessor.process(raw_a) if preprocess else raw_a
            proc_b = self.preprocessor.process(raw_b) if preprocess else raw_b
            if proc_a and proc_a == proc_b:
                scores[idx] = 1.0
                continue
            non_identical_indices.append(idx)
            non_identical_proc.append((proc_a, proc_b))

        if not non_identical_proc:
            return scores

        if self.symmetry_mode == "canonical_sort":
            ordered = [(a, b) if a <= b else (b, a) for a, b in non_identical_proc]
            logits = self._forward_logits(ordered, batch_size=batch_size)
            probs = logits_to_probs(logits, temperature=self.temperature)
        else:
            forward_and_backward: list[tuple[str, str]] = []
            for a, b in non_identical_proc:
                forward_and_backward.append((a, b))
                forward_and_backward.append((b, a))
            logits = self._forward_logits(forward_and_backward, batch_size=batch_size)
            all_probs = logits_to_probs(logits, temperature=self.temperature)
            probs = 0.5 * (all_probs[0::2] + all_probs[1::2])

        for out_idx, prob in zip(non_identical_indices, probs.tolist(), strict=True):
            scores[out_idx] = float(prob)
        return scores

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        """Rerank FAISS candidate dictionaries using calibrated cross-encoder scores."""
        if not candidates:
            return []
        pairs = [(query, str(cand.get("raw_text", ""))) for cand in candidates]
        scores = self.predict(pairs, batch_size=batch_size, preprocess=True)
        reranked = [
            {**cand, "score": float(score)}
            for cand, score in zip(candidates, scores.tolist(), strict=True)
        ]
        reranked.sort(key=lambda item: float(item["score"]), reverse=True)
        return reranked

    def save_metadata(
        self,
        output_dir: str | Path,
        *,
        model_name: str | None = None,
    ) -> CrossEncoderMetadata:
        """Write verified metadata.json with SHA-256 fingerprint for an existing checkpoint."""
        out_dir = Path(output_dir)
        fingerprint = compute_cross_encoder_fingerprint(
            out_dir,
            self.preprocessor,
            max_length=self.max_length,
            truncation=self.truncation,
            symmetry_mode=self.symmetry_mode,
            stage=self.stage,
        )
        metadata = CrossEncoderMetadata(
            model_name=model_name or self.model_name,
            stage=self.stage,
            max_length=self.max_length,
            truncation=self.truncation,
            symmetry_mode=self.symmetry_mode,
            preprocess_config=asdict(self.preprocessor.config),
            segmenter=self.preprocessor.segmenter_name,
            temperature=self.temperature,
            threshold=self.threshold,
            fingerprint=fingerprint,
        )
        meta_path = out_dir / "metadata.json"
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_dir, delete=False) as out:
                temporary = Path(out.name)
                json.dump(asdict(metadata), out, ensure_ascii=False, indent=2, allow_nan=False)
                out.write("\n")
            os.replace(temporary, meta_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

        return metadata

    def save_artifacts(
        self,
        output_dir: str | Path,
        *,
        model_name: str | None = None,
    ) -> CrossEncoderMetadata:
        """Save model, tokenizer, and verified metadata.json with SHA-256 fingerprint."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out_dir))
        self.tokenizer.save_pretrained(str(out_dir))
        return self.save_metadata(out_dir, model_name=model_name)

    @classmethod
    def load(
        cls,
        checkpoint_dir: str | Path,
        preprocessor: TextPreprocessor,
        *,
        expected_max_length: int | None = None,
        expected_truncation: str | None = None,
        expected_symmetry_mode: str | None = None,
        device: str | None = None,
        fp16: bool = False,
    ) -> PhoBERTCrossEncoder:
        """Load cross-encoder checkpoint and fail fast if metadata or fingerprint mismatches."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        ckpt = Path(checkpoint_dir)
        meta_path = ckpt / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing cross-encoder metadata.json in {ckpt}")

        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict):
            raise ValueError(f"Invalid metadata.json format in {ckpt}")

        if raw_meta.get("artifact_version") != _ARTIFACT_VERSION:
            raise ValueError(f"Unsupported artifact_version: {raw_meta.get('artifact_version')!r}")

        max_length = int(raw_meta["max_length"])
        truncation = str(raw_meta["truncation"])
        symmetry_mode = str(raw_meta["symmetry_mode"])
        stage = int(raw_meta["stage"])
        temperature = float(raw_meta["temperature"])
        threshold = float(raw_meta["threshold"])
        model_name = str(raw_meta.get("model_name", str(ckpt)))

        if expected_max_length is not None and max_length != expected_max_length:
            raise ValueError(
                f"Cross-encoder max_length mismatch: artifact={max_length}, "
                f"config={expected_max_length}"
            )
        if expected_truncation is not None and truncation != expected_truncation:
            raise ValueError(
                f"Cross-encoder truncation mismatch: artifact={truncation!r}, "
                f"config={expected_truncation!r}"
            )
        if expected_symmetry_mode is not None and symmetry_mode != expected_symmetry_mode:
            raise ValueError(
                f"Cross-encoder symmetry_mode mismatch: artifact={symmetry_mode!r}, "
                f"config={expected_symmetry_mode!r}"
            )
        if raw_meta.get("segmenter") != preprocessor.segmenter_name:
            raise ValueError(
                f"Cross-encoder segmenter mismatch: artifact={raw_meta.get('segmenter')!r}, "
                f"running={preprocessor.segmenter_name!r}"
            )
        if raw_meta.get("preprocess_config") != asdict(preprocessor.config):
            raise ValueError(
                "Cross-encoder preprocessing config does not match running configuration."
            )

        expected_fp = compute_cross_encoder_fingerprint(
            ckpt,
            preprocessor,
            max_length=max_length,
            truncation=truncation,
            symmetry_mode=symmetry_mode,
            stage=stage,
        )
        if raw_meta.get("fingerprint") != expected_fp:
            raise ValueError(
                f"Cross-encoder fingerprint mismatch in {ckpt}. "
                "Weights, tokenizer, or preprocessing config changed."
            )

        tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
        return cls(
            model=model,
            tokenizer=tokenizer,
            preprocessor=preprocessor,
            max_length=max_length,
            truncation=truncation,
            symmetry_mode=symmetry_mode,
            temperature=temperature,
            threshold=threshold,
            stage=stage,
            model_name=model_name,
            device=device,
            fp16=fp16,
        )
