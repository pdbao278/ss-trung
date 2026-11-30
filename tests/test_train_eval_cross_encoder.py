from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from src.config import load_cross_encoder_config
from src.eval_cross_encoder import (
    compute_classification_metrics,
    evaluate_stage1_dev,
    evaluate_stage1_test,
    evaluate_stage2_dev,
    evaluate_stage2_test,
    find_best_threshold_f1,
    find_best_threshold_stage2,
)
from src.eval_cross_encoder import main as eval_main
from src.train_cross_encoder import (
    build_stage1_training_pairs,
    run_word_segmentation_ablation,
    train_stage1,
    train_stage2,
)
from tests.conftest import FakeCrossEncoder


class _TrainableFakeTokenizer:
    def __call__(
        self,
        text: list[str],
        text_pair: list[str],
        padding: bool = True,
        truncation: str = "longest_first",
        max_length: int = 256,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del padding, truncation, max_length, return_tensors
        feats = []
        for a, b in zip(text, text_pair, strict=True):
            ta = set(a.lower().split())
            tb = set(b.lower().split())
            jac = len(ta & tb) / max(len(ta | tb), 1)
            feats.append([1.0, jac])
        x = torch.tensor(feats, dtype=torch.float32)
        mask = torch.ones((len(text), 2), dtype=torch.long)
        return {"input_ids": x, "attention_mask": mask}

    def save_pretrained(self, out_dir: str | Path) -> None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (target / "vocab.txt").write_text("<s>\n</s>\n", encoding="utf-8")
        (target / "bpe.codes").write_text("#version: 0.2\n", encoding="utf-8")


class _TrainableFakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = torch.nn.Linear(2, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> Any:
        del attention_mask
        logits = self.head(input_ids.float())
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        return SimpleNamespace(logits=logits, loss=loss)

    def save_pretrained(self, out_dir: str | Path) -> None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.safetensors").write_bytes(b"trained-weights")
        (target / "config.json").write_text('{"model_type": "roberta"}', encoding="utf-8")


def _write_synthetic_stage1_workspace(tmp_path: Path) -> Path:
    viepaws = tmp_path / "ViePAWS"
    viepaws.mkdir()
    train = [
        {
            "id": "1",
            "sentence1": "Học Python cơ bản",
            "sentence2": "Python cơ bản học sao",
            "label": 1,
        },
        {"id": "2", "sentence1": "Nấu phở bò ngon", "sentence2": "Cách nấu phở bò", "label": 1},
        {"id": "3", "sentence1": "Học Python cơ bản", "sentence2": "Mua vé máy bay", "label": 0},
        {
            "id": "4",
            "sentence1": "Nấu phở bò ngon",
            "sentence2": "Sửa máy tính tại nhà",
            "label": 0,
        },
    ]
    dev = [
        {"id": "d1", "sentence1": "Học Python nhanh", "sentence2": "Cách học Python", "label": 1},
        {"id": "d2", "sentence1": "Học Python nhanh", "sentence2": "Giá vé tàu hỏa", "label": 0},
    ]
    test = [
        {
            "id": "t1",
            "sentence1": "Học Python cơ bản",
            "sentence2": "Học lập trình Python",
            "label": 1,
        },
        {
            "id": "t2",
            "sentence1": "Câu hỏi hoàn toàn mới 1",
            "sentence2": "Câu hỏi hoàn toàn mới 2",
            "label": 0,
        },
    ]
    (viepaws / "train.json").write_text(json.dumps(train, ensure_ascii=False), encoding="utf-8")
    (viepaws / "dev.json").write_text(json.dumps(dev, ensure_ascii=False), encoding="utf-8")
    (viepaws / "test.json").write_text(json.dumps(test, ensure_ascii=False), encoding="utf-8")

    hard_path = tmp_path / "hard_pairs.json"
    hard_path.write_text(
        json.dumps(
            {
                "train": [["negation", "A", "A giống", "Không A"]],
                "validation": [["negation", "Đi học", "Tới trường", "Không đi học"]],
                "test": [["time", "Trước 8 giờ", "Chưa tới 8 giờ", "Sau 8 giờ"]],
                "examples": [["scope", "Mở cửa mấy giờ", "Giờ mở cửa", "Đóng cửa mấy giờ"]],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cfg = {
        "seed": 42,
        "preprocessing": {
            "use_word_segmentation": False,
            "lowercase": False,
            "prefix": "",
            "tokenizer_backend": "pyvi",
        },
        "model": {
            "backbone_name": "vinai/phobert-base-v2",
            "max_length": 256,
            "truncation": "longest_first",
            "symmetry_mode": "canonical_sort",
            "output_dir": str(tmp_path / "ce_out"),
            "stage1_dir": str(tmp_path / "ce_out" / "stage1"),
            "best_model_dir": str(tmp_path / "ce_out" / "best"),
        },
        "data": {
            "viepaws_dir": str(viepaws),
            "hard_pairs_path": str(hard_path),
            "viqp_processed_dir": str(tmp_path / "processed"),
            "viqp_train_max_pairs": 0,
        },
        "training": {
            "stage1": {
                "epochs": 2,
                "batch_size": 2,
                "grad_accum_steps": 1,
                "learning_rate": 1.0e-3,
                "warmup_ratio": 0.1,
                "weight_decay": 0.0,
                "fp16": False,
                "bf16": False,
                "bidirectional_augment": True,
                "save_total_limit": 1,
                "logging_steps": 1,
            }
        },
        "evaluation": {
            "batch_size": 4,
            "reports_dir": str(tmp_path / "reports"),
            "fit_temperature": True,
        },
        "serving": {
            "candidate_k": 25,
            "use_as_reranker": True,
        },
    }
    cfg_path = tmp_path / "cross_encoder.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_find_best_threshold_f1_breaks_ties_to_higher_threshold() -> None:
    scores = np.array([0.9, 0.7, 0.4, 0.2], dtype=np.float32)
    labels = np.array([1, 1, 0, 0], dtype=np.int64)

    thr, best_f1 = find_best_threshold_f1(scores, labels)
    # 0.7 achieves F1=1.0 (any threshold in (0.4, 0.7] gives F1=1.0; highest candidate is 0.7)
    assert best_f1 == pytest.approx(1.0)
    assert thr == pytest.approx(0.7)


def test_compute_classification_metrics_computes_fpr_and_counts() -> None:
    scores = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.1], dtype=np.float32)
    labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    m = compute_classification_metrics(scores, labels, threshold=0.5)
    assert m.tp == 2
    assert m.fn == 1
    assert m.fp == 1
    assert m.tn == 2
    assert m.fpr == pytest.approx(1 / 3)
    assert m.f1 == pytest.approx(2 / 3)


def test_evaluate_stage1_dev_and_test_produce_unseen_and_hard_reports(tmp_path: Path) -> None:
    cfg_path = _write_synthetic_stage1_workspace(tmp_path)
    cfg = load_cross_encoder_config(cfg_path)
    ce = FakeCrossEncoder(threshold=0.5)

    dev_res = evaluate_stage1_dev(ce, cfg, write_reports=True)
    assert dev_res["dev_viepaws"]["num_pairs"] == 2
    assert (Path(cfg.evaluation.reports_dir) / "cross_encoder_stage1_dev.md").is_file()

    test_res = evaluate_stage1_test(ce, cfg, write_reports=True)
    assert test_res["test_viepaws_all"]["num_pairs"] == 2
    assert test_res["test_viepaws_unseen"]["num_pairs"] == 1
    assert test_res["hard_pairs_test"]["overall"]["num_pairs"] == 2
    assert len(test_res["standard_logic_examples"]) == 5
    assert (Path(cfg.evaluation.reports_dir) / "cross_encoder_stage1_test.md").is_file()


def test_train_stage1_runs_with_fake_model_and_writes_verified_artifacts(tmp_path: Path) -> None:
    cfg_path = _write_synthetic_stage1_workspace(tmp_path)
    cfg = load_cross_encoder_config(cfg_path)
    summary = train_stage1(
        cfg_path,
        device_override="cpu",
        model_factory=lambda _: _TrainableFakeModel(),
        tokenizer_factory=lambda _: _TrainableFakeTokenizer(),
    )

    assert summary["best_epoch"] >= 1
    assert (Path(cfg.model.best_model_dir) / "metadata.json").is_file()
    meta = json.loads((Path(cfg.model.best_model_dir) / "metadata.json").read_text("utf-8"))
    assert meta["stage"] == 1
    assert meta["max_length"] == 256
    assert meta["truncation"] == "longest_first"
    assert len(meta["fingerprint"]) == 64

    # Bidirectional augmentation doubles the 4 synthetic pairs to 8.
    from src.preprocessing import TextPreprocessor

    train_pairs, dev_pairs = build_stage1_training_pairs(
        cfg, TextPreprocessor.from_config(cfg.preprocessing)
    )
    assert len(train_pairs) == 8
    assert len(dev_pairs) == 2


def test_word_segmentation_ablation_and_eval_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_synthetic_stage1_workspace(tmp_path)
    ab_res = run_word_segmentation_ablation(
        cfg_path,
        epochs=1,
        device_override="cpu",
        model_factory=lambda _: _TrainableFakeModel(),
        tokenizer_factory=lambda _: _TrainableFakeTokenizer(),
    )
    assert "with_segmentation" in ab_res and "without_segmentation" in ab_res
    reports_dir = Path(load_cross_encoder_config(cfg_path).evaluation.reports_dir)
    assert (reports_dir / "cross_encoder_word_seg_ablation.md").is_file()

    # Test eval CLI for dev and test with mocked PhoBERTCrossEncoder.load
    from src import eval_cross_encoder as eval_mod

    monkeypatch.setattr(
        eval_mod.PhoBERTCrossEncoder,
        "load",
        classmethod(lambda cls, *args, **kwargs: FakeCrossEncoder(threshold=0.5)),
    )
    eval_main(["--config", str(cfg_path), "--stage", "1", "--split", "dev"])
    eval_main(["--config", str(cfg_path), "--stage", "1", "--split", "test", "--sbert-config", ""])
    assert (reports_dir / "cross_encoder_stage1_dev.json").is_file()
    assert (reports_dir / "cross_encoder_stage1_test.json").is_file()

    # Single-class threshold edge case
    thr, _ = find_best_threshold_f1(np.array([0.8, 0.2]), np.array([1, 1]))
    assert thr == pytest.approx(0.5)


def _setup_stage2_synthetic_data(tmp_path: Path) -> Path:
    cfg_path = _write_synthetic_stage1_workspace(tmp_path)
    import pandas as pd

    vilex_dir = tmp_path / "ViLexNorm"
    vilex_dir.mkdir()
    pd.DataFrame(
        {
            "original": [
                "ko bik sao nữa",
                "chưa đóng hp thì sao",
                "tối đa 3 ng thui",
                "bình thường",
            ],
            "normalized": [
                "không biết sao nữa",
                "chưa đóng học phí thì sao",
                "tối đa 3 người thôi",
                "bình thường",
            ],
        }
    ).to_csv(vilex_dir / "train.csv", index=False)
    pd.DataFrame(
        {
            "original": ["đc rùi bạn ui", "ok"],
            "normalized": ["được rồi bạn ơi", "ok"],
        }
    ).to_csv(vilex_dir / "dev.csv", index=False)
    pd.DataFrame(
        {
            "original": ["mik k đi đâu", "haha"],
            "normalized": ["mình không đi đâu", "haha"],
        }
    ).to_csv(vilex_dir / "test.csv", index=False)

    chat_dir = tmp_path / "chat_pairs"
    chat_dir.mkdir()
    dev_rows = [
        {
            "id": "d1",
            "cluster_id": "dc1",
            "sentence1": "ko đi học ak?",
            "sentence2": "Không đi học à?",
            "label": 1,
            "category": "chat_vs_standard",
        },
        {
            "id": "d2",
            "cluster_id": "dc2",
            "sentence1": "chưa đóng hp",
            "sentence2": "Đã đóng học phí",
            "label": 0,
            "category": "negation_condition",
        },
    ]
    test_rows = [
        {
            "id": "t1",
            "cluster_id": "tc1",
            "sentence1": "doi mk o dau?",
            "sentence2": "doi mat khau o dau?",
            "label": 1,
            "category": "both_chat_no_accent",
        },
        {
            "id": "t2",
            "cluster_id": "tc2",
            "sentence1": "máy HP còn bh ko?",
            "sentence2": "Máy HP được đổi trả không?",
            "label": 0,
            "category": "ambiguous_abbrev",
        },
    ]
    (chat_dir / "dev.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8"
    )
    (chat_dir / "test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8"
    )

    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["data"]["vilexnorm_dir"] = str(vilex_dir)
    raw_cfg["data"]["chat_pairs_dir"] = str(chat_dir)
    raw_cfg["training"]["stage2"] = {
        "epochs": 1,
        "batch_size": 2,
        "grad_accum_steps": 1,
        "learning_rate": 1.0e-3,
        "warmup_ratio": 0.1,
        "weight_decay": 0.0,
        "fp16": False,
        "bf16": False,
        "bidirectional_augment": True,
        "chat_mix_ratio": 0.25,
        "drop_diacritics_rate": 0.15,
    }
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_find_best_threshold_stage2_enforces_max_fpr_and_maximizes_recall() -> None:
    scores = np.array([0.95, 0.85, 0.70, 0.65, 0.55, 0.20], dtype=np.float32)
    labels = np.array([1, 1, 1, 0, 1, 0], dtype=np.int64)

    # At thr=0.70 -> FP=0/2 (FPR=0.0 <= 0.10), TP=3/4 (Recall=0.75)
    # At thr=0.55 -> FP=1/2 (FPR=0.50 > 0.10) -> rejected!
    thr, metrics = find_best_threshold_stage2(scores, labels, max_fpr=0.10)
    assert metrics.fpr <= 0.10
    assert metrics.recall == pytest.approx(0.75)
    assert thr == pytest.approx(0.70)


def test_evaluate_stage2_dev_and_test_and_train_stage2_with_fake_model(tmp_path: Path) -> None:
    cfg_path = _setup_stage2_synthetic_data(tmp_path)
    cfg = load_cross_encoder_config(cfg_path)
    ce = FakeCrossEncoder(threshold=0.5)

    dev_res = evaluate_stage2_dev(ce, cfg, write_reports=True)
    assert dev_res["vilexnorm_dev"]["original_count"] == 2
    assert dev_res["vilexnorm_dev"]["filtered_count"] == 1
    assert dev_res["chat_dev"]["overall"]["num_pairs"] == 2
    assert (Path(cfg.evaluation.reports_dir) / "cross_encoder_stage2_dev.md").is_file()

    test_res = evaluate_stage2_test(ce, cfg, write_reports=True)
    assert test_res["vilexnorm_test"]["filtered_count"] == 1
    assert test_res["chat_test"]["overall"]["num_pairs"] == 2
    assert (Path(cfg.evaluation.reports_dir) / "cross_encoder_stage2_test.md").is_file()

    summary = train_stage2(
        cfg_path,
        device_override="cpu",
        model_factory=lambda _: _TrainableFakeModel(),
        tokenizer_factory=lambda _: _TrainableFakeTokenizer(),
    )
    assert summary["stage"] == 2
    assert 0.0 < summary["mix_stats"]["actual_chat_ratio"] <= 0.5
    assert (Path(cfg.model.output_dir) / "stage2" / "metadata.json").is_file()
