from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np

from src.preprocessing import TextPreprocessor

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


_ARTIFACT_VERSION = 2
_CHECKPOINT_FILES = (
    "model.safetensors",
    "config.json",
    "vocab.txt",
    "bpe.codes",
    "tokenizer_config.json",
)
_NEGATION = re.compile(r"\b(?:không|chưa|chẳng|chả)\b")
_DOUBLE_NEGATION = re.compile(r"\b(?:không|chẳng|chả)\s+thể(?:\s+nào)?\s+(?:không|chẳng|chả)\b")
_WORD = re.compile(r"\b\w+\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_DIRECTION = (
    (r"\btrước\b", r"\bsau\b"),
    (r"\btối đa\b|\bnhiều nhất\b", r"\btối thiểu\b|\bít nhất\b"),
    (r"\b(?:trên|vượt)\s+\d", r"\bdưới\s+\d"),
)
_OPERATOR_PAIRS = [(re.compile(left), re.compile(right)) for left, right in _DIRECTION]


def verifier_fingerprint(checkpoint: Path, preprocessor: TextPreprocessor, max_length: int) -> str:
    """Bind learned coefficients to the local weights, tokenizer and preprocessing."""
    digest = hashlib.sha256()
    for name in _CHECKPOINT_FILES:
        with (checkpoint / name).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    for name in ("added_tokens.json", "tokenizer.json", "special_tokens_map.json"):
        path = checkpoint / name
        if path.is_file():
            with path.open("rb") as stream:
                digest.update(name.encode())
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    signature = {
        "preprocessing": asdict(preprocessor.config),
        "examples": preprocessor.process_batch(
            ["Không thể không muốn đi chơi.", "Hạn nộp hồ sơ là ngày 15."]
        ),
        "max_length": max_length,
    }
    digest.update(json.dumps(signature, sort_keys=True).encode())
    return digest.hexdigest()


def _operator_features(first: str, second: str) -> list[float]:
    # These are classifier inputs. An isolated word change does not determine the label.
    left = first.lower().replace("_", " ")
    right = second.lower().replace("_", " ")
    left_polarity = _DOUBLE_NEGATION.sub(" ", left)
    right_polarity = _DOUBLE_NEGATION.sub(" ", right)
    negation_difference = abs(
        len(_NEGATION.findall(left_polarity)) - len(_NEGATION.findall(right_polarity))
    )
    same_predicate = _WORD.findall(_NEGATION.sub(" ", left_polarity)) == _WORD.findall(
        _NEGATION.sub(" ", right_polarity)
    )
    left_numbers = set(_NUMBER.findall(left))
    right_numbers = set(_NUMBER.findall(right))
    features = [
        float(negation_difference),
        float(same_predicate and negation_difference == 1),
        float(bool(left_numbers and right_numbers and left_numbers != right_numbers)),
    ]
    for lower, upper in _OPERATOR_PAIRS:
        left_direction = int(bool(lower.search(left))) - int(bool(upper.search(left)))
        right_direction = int(bool(lower.search(right))) - int(bool(upper.search(right)))
        features.append(float(left_direction * right_direction == -1))
    return features


class PairFeatureEncoder:
    """Encode both sentences together with the existing, frozen PhoBERT backbone."""

    def __init__(self, encoder: SentenceTransformer) -> None:
        self.backbone = encoder[0].auto_model
        self.tokenizer = encoder.tokenizer
        self.max_length = int(encoder.max_seq_length)
        self.size = 2 * self.backbone.config.hidden_size + 3 + len(_OPERATOR_PAIRS)
        self.backbone.eval()

    def encode(self, pairs: Sequence[tuple[str, str]], batch_size: int = 16) -> np.ndarray:
        import torch
        from torch.nn.functional import normalize

        if not pairs:
            return np.empty((0, self.size), dtype=np.float32)
        batches = []
        device = next(self.backbone.parameters()).device
        for start in range(0, len(pairs), batch_size):
            # Sentence equivalence is symmetric. Canonical order needs one forward pass.
            ordered = [sorted(pair) for pair in pairs[start : start + batch_size]]
            first, second = zip(*ordered, strict=True)
            tokens = self.tokenizer(
                list(first),
                list(second),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_special_tokens_mask=True,
                return_tensors="pt",
            ).to(device)
            special = tokens.pop("special_tokens_mask").bool()
            content = tokens["attention_mask"].bool() & ~special
            separators = tokens["input_ids"].eq(self.tokenizer.sep_token_id) & special
            after_separator = separators.cumsum(1) > 0
            with torch.inference_mode():
                hidden = self.backbone(**tokens).last_hidden_state.float()
                left = content & ~after_separator
                right = content & after_separator
                left_mean = (hidden * left.unsqueeze(-1)).sum(1) / left.sum(
                    1, keepdim=True
                ).clamp_min(1)
                right_mean = (hidden * right.unsqueeze(-1)).sum(1) / right.sum(
                    1, keepdim=True
                ).clamp_min(1)
                difference = (normalize(left_mean) - normalize(right_mean)).abs()
                contextual = torch.cat((normalize(hidden[:, 0]), difference), dim=1).cpu().numpy()
            operators = np.asarray([_operator_features(a, b) for a, b in ordered], dtype=np.float32)
            batches.append(np.concatenate((contextual, operators), axis=1))
        return np.concatenate(batches, axis=0)


@dataclass(frozen=True)
class PairVerifier:
    features: PairFeatureEncoder
    weights: np.ndarray
    intercept: float
    threshold: float

    def score_features(self, features: np.ndarray, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        logits = features @ self.weights + self.intercept
        scores = np.exp(-np.logaddexp(0.0, -logits))
        return np.where([a == b for a, b in pairs], 1.0, scores)

    def predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return self.score_features(self.features.encode(pairs), pairs)

    def write(self, path: Path, fingerprint: str) -> None:
        payload = {
            "version": _ARTIFACT_VERSION,
            "fingerprint": fingerprint,
            "weights": self.weights.tolist(),
            "intercept": self.intercept,
            "threshold": self.threshold,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as out:
                temporary = Path(out.name)
                json.dump(payload, out, allow_nan=False)
                out.write("\n")
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(
        cls,
        path: Path,
        encoder: SentenceTransformer,
        checkpoint: Path,
        preprocessor: TextPreprocessor,
    ) -> PairVerifier:
        payload = json.loads(path.read_text(encoding="utf-8"))
        features = PairFeatureEncoder(encoder)
        fingerprint = verifier_fingerprint(checkpoint, preprocessor, features.max_length)
        if payload.get("version") != _ARTIFACT_VERSION or payload.get("fingerprint") != fingerprint:
            raise ValueError("Pair verifier does not match the checkpoint or preprocessing.")
        weights = np.asarray(payload["weights"], dtype=np.float64)
        intercept = float(payload["intercept"])
        threshold = float(payload["threshold"])
        if (
            weights.shape != (features.size,)
            or not np.isfinite(weights).all()
            or not np.isfinite(intercept)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("Invalid pair verifier weights or threshold.")
        return cls(features, weights, intercept, threshold)
