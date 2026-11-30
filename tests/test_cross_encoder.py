from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.config import PreprocessingConfig
from src.cross_encoder import (
    CrossEncoderMetadata,
    PhoBERTCrossEncoder,
    compute_cross_encoder_fingerprint,
    fit_temperature,
    logits_to_probs,
)
from src.preprocessing import TextPreprocessor


class _FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        text: list[str],
        text_pair: list[str],
        padding: bool = True,
        truncation: str = "longest_first",
        max_length: int = 256,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        self.calls.append(
            {
                "text": list(text),
                "text_pair": list(text_pair),
                "padding": padding,
                "truncation": truncation,
                "max_length": max_length,
                "return_tensors": return_tensors,
            }
        )
        batch = len(text)
        # Encode asymmetric signal based on length difference so directional logits differ.
        ids = torch.tensor(
            [[len(a), len(b)] for a, b in zip(text, text_pair, strict=True)],
            dtype=torch.long,
        )
        mask = torch.ones((batch, 2), dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask}

    def save_pretrained(self, out_dir: str | Path) -> None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (target / "vocab.txt").write_text("<s>\n</s>\n", encoding="utf-8")
        (target / "bpe.codes").write_text("#version: 0.2\n", encoding="utf-8")


class _FakeHFClassifier:
    def __init__(self) -> None:
        self.param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self) -> Any:
        return iter([self.param])

    def eval(self) -> _FakeHFClassifier:
        return self

    def to(self, device: str) -> _FakeHFClassifier:
        del device
        return self

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        del attention_mask
        # Intentionally asymmetric logits: depends on (len_a - len_b) and total length.
        len_a = input_ids[:, 0].float()
        len_b = input_ids[:, 1].float()
        pos_logit = (len_a - 0.5 * len_b) * 0.1
        neg_logit = torch.zeros_like(pos_logit)
        logits = torch.stack([neg_logit, pos_logit], dim=1)
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, out_dir: str | Path) -> None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.safetensors").write_bytes(b"fake-safetensors-weights")
        (target / "config.json").write_text('{"model_type": "roberta"}', encoding="utf-8")


def _prep(use_seg: bool = False) -> TextPreprocessor:
    return TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=use_seg,
            lowercase=False,
            prefix="",
            tokenizer_backend="pyvi",
        )
    )


def test_logits_to_probs_and_temperature_scaling_calibration() -> None:
    # Overconfident logits with occasional errors -> temperature > 1 should reduce NLL.
    logits = np.array(
        [
            [-4.0, 4.0],
            [-3.5, 3.5],
            [4.0, -4.0],
            [3.5, -3.5],
            [-3.0, 3.0],  # misclassified positive/negative to avoid T->0
            [3.0, -3.0],
        ],
        dtype=np.float32,
    )
    labels = np.array([1, 1, 0, 0, 0, 1], dtype=np.int64)

    probs_t1 = logits_to_probs(logits, temperature=1.0)
    temp = fit_temperature(logits, labels)
    probs_cal = logits_to_probs(logits, temperature=temp)

    assert temp > 1.0
    eps = 1e-12
    nll_before = -np.mean(
        labels * np.log(np.clip(probs_t1, eps, 1 - eps))
        + (1 - labels) * np.log(np.clip(1 - probs_t1, eps, 1 - eps))
    )
    nll_after = -np.mean(
        labels * np.log(np.clip(probs_cal, eps, 1 - eps))
        + (1 - labels) * np.log(np.clip(1 - probs_cal, eps, 1 - eps))
    )
    assert nll_after < nll_before


@pytest.mark.parametrize("symmetry_mode", ["canonical_sort", "bidirectional_avg"])
def test_cross_encoder_symmetry_modes_and_tokenizer_params(symmetry_mode: str) -> None:
    tok = _FakeTokenizer()
    model = _FakeHFClassifier()
    ce = PhoBERTCrossEncoder(
        model=model,
        tokenizer=tok,
        preprocessor=_prep(),
        max_length=256,
        truncation="longest_first",
        symmetry_mode=symmetry_mode,
        temperature=1.2,
        threshold=0.55,
    )

    s1 = "Câu hỏi ngắn."
    s2 = "Đây là một câu hỏi dài hơn rất nhiều."
    scores = ce.predict([(s1, s2), (s2, s1), (s1, f"  {s1}  ")])

    assert scores[0] == pytest.approx(scores[1], abs=1e-6)
    assert scores[2] == pytest.approx(1.0)
    assert tok.calls[0]["max_length"] == 256
    assert tok.calls[0]["truncation"] == "longest_first"
    if symmetry_mode == "canonical_sort":
        assert len(tok.calls[0]["text"]) == 2  # third identical pair skipped
    else:
        assert len(tok.calls[0]["text"]) == 4  # 2 pairs * 2 directions


def test_cross_encoder_save_load_and_fail_fast_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prep = _prep()
    tok = _FakeTokenizer()
    model = _FakeHFClassifier()
    ce = PhoBERTCrossEncoder(
        model=model,
        tokenizer=tok,
        preprocessor=prep,
        max_length=256,
        truncation="longest_first",
        symmetry_mode="canonical_sort",
        temperature=1.4,
        threshold=0.62,
        stage=1,
        model_name="vinai/phobert-base-v2",
    )

    ckpt_dir = tmp_path / "ckpt"
    meta = ce.save_artifacts(ckpt_dir)
    assert isinstance(meta, CrossEncoderMetadata)
    assert (ckpt_dir / "metadata.json").is_file()

    # Patch HF AutoTokenizer/AutoModelForSequenceClassification so load() stays offline & fast.
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: _FakeTokenizer()),
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: _FakeHFClassifier()),
    )

    loaded = PhoBERTCrossEncoder.load(ckpt_dir, preprocessor=prep, device="cpu")
    assert loaded.threshold == pytest.approx(0.62)
    assert loaded.temperature == pytest.approx(1.4)
    assert loaded.max_length == 256

    # Mismatch in preprocessing config must fail fast.
    wrong_prep = _prep(use_seg=True)
    with pytest.raises(ValueError, match="fingerprint|preprocessing|segmenter"):
        PhoBERTCrossEncoder.load(ckpt_dir, preprocessor=wrong_prep, device="cpu")

    # Tampering weights must invalidate fingerprint and fail fast.
    (ckpt_dir / "model.safetensors").write_bytes(b"corrupted-weights")
    with pytest.raises(ValueError, match="fingerprint"):
        PhoBERTCrossEncoder.load(ckpt_dir, preprocessor=prep, device="cpu")

    # Missing metadata.json must fail fast.
    (ckpt_dir / "metadata.json").unlink()
    with pytest.raises(FileNotFoundError, match="metadata.json"):
        PhoBERTCrossEncoder.load(ckpt_dir, preprocessor=prep, device="cpu")


def test_compute_fingerprint_changes_when_config_changes(tmp_path: Path) -> None:
    for name in (
        "model.safetensors",
        "config.json",
        "vocab.txt",
        "bpe.codes",
        "tokenizer_config.json",
    ):
        (tmp_path / name).write_text(name, encoding="utf-8")

    prep = _prep()
    fp1 = compute_cross_encoder_fingerprint(
        tmp_path,
        prep,
        max_length=256,
        truncation="longest_first",
        symmetry_mode="canonical_sort",
        stage=1,
    )
    fp2 = compute_cross_encoder_fingerprint(
        tmp_path,
        prep,
        max_length=128,
        truncation="longest_first",
        symmetry_mode="canonical_sort",
        stage=1,
    )
    assert fp1 != fp2
    meta_dict = asdict(
        CrossEncoderMetadata(
            model_name="vinai/phobert-base-v2",
            stage=1,
            max_length=256,
            truncation="longest_first",
            symmetry_mode="canonical_sort",
            preprocess_config=asdict(prep.config),
            segmenter=prep.segmenter_name,
            temperature=1.0,
            threshold=0.5,
            fingerprint=fp1,
        )
    )
    assert json.loads(json.dumps(meta_dict))["fingerprint"] == fp1


def test_cross_encoder_rerank_and_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert logits_to_probs(np.empty((0, 2), dtype=np.float32)).size == 0
    probs_1d = logits_to_probs(np.array([0.0, 2.0, -2.0], dtype=np.float32), temperature=1.0)
    assert probs_1d[0] == pytest.approx(0.5)
    assert probs_1d[1] > 0.8
    assert probs_1d[2] < 0.2

    with pytest.raises(ValueError, match="temperature"):
        logits_to_probs(np.array([0.0]), temperature=0.0)

    # Single-class fit_temperature falls back cleanly to 1.0
    assert fit_temperature(np.array([[1.0, -1.0], [-1.0, 1.0]]), np.array([1, 1])) == pytest.approx(
        1.0
    )

    prep = _prep()
    ce = PhoBERTCrossEncoder(
        model=_FakeHFClassifier(),
        tokenizer=_FakeTokenizer(),
        preprocessor=prep,
        max_length=256,
        truncation="longest_first",
        symmetry_mode="canonical_sort",
    )
    assert ce.rerank("Học Python", []) == []
    reranked = ce.rerank(
        "Học Python",
        [
            {"id": 0, "raw_text": "Học Python rất nhanh và hiệu quả"},
            {"id": 1, "raw_text": "Học Python"},
        ],
    )
    assert reranked[0]["raw_text"] == "Học Python"
    assert reranked[0]["score"] == pytest.approx(1.0)

    ckpt = tmp_path / "ce_ckpt"
    ce.save_artifacts(ckpt)

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: _FakeTokenizer()),
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: _FakeHFClassifier()),
    )

    with pytest.raises(ValueError, match="max_length"):
        PhoBERTCrossEncoder.load(ckpt, preprocessor=prep, expected_max_length=128, device="cpu")
    with pytest.raises(ValueError, match="truncation"):
        PhoBERTCrossEncoder.load(
            ckpt, preprocessor=prep, expected_truncation="only_first", device="cpu"
        )
    with pytest.raises(ValueError, match="symmetry_mode"):
        PhoBERTCrossEncoder.load(
            ckpt, preprocessor=prep, expected_symmetry_mode="bidirectional_avg", device="cpu"
        )
