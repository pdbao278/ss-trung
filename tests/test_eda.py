from __future__ import annotations

from pathlib import Path

import pytest

from src.eda import (
    EdaReport,
    compute_eda_stats,
    infer_pair_columns,
    render_eda_markdown,
)


def test_infer_pair_columns_prefers_configured_columns_when_present() -> None:
    cols = ["id", "question", "paraphrase"]
    assert infer_pair_columns(cols, "question", "paraphrase") == ("question", "paraphrase")


def test_infer_pair_columns_detects_common_viqp_and_paraphrase_aliases() -> None:
    assert infer_pair_columns(["source", "target"], "question", "paraphrase") == (
        "source",
        "target",
    )
    assert infer_pair_columns(["text1", "text2"], "question", "paraphrase") == (
        "text1",
        "text2",
    )
    assert infer_pair_columns(["input_text", "target_text"], "question", "paraphrase") == (
        "input_text",
        "target_text",
    )


def test_infer_pair_columns_falls_back_to_first_two_non_id_columns() -> None:
    assert infer_pair_columns(["idx", "q_a", "q_b"], "question", "paraphrase") == ("q_a", "q_b")


def test_infer_pair_columns_raises_when_fewer_than_two_columns() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        infer_pair_columns(["only_one"], "question", "paraphrase")


def test_compute_eda_stats_detects_duplicates_overlaps_and_percentiles() -> None:
    train_pairs = [
        ("Câu hỏi 1 là gì?", "Ý nghĩa câu hỏi 1?"),
        ("Ý nghĩa câu hỏi 1?", "Câu hỏi 1 là gì?"),  # reverse duplicate
        ("Câu giống nhau?", "Câu giống nhau?"),  # self duplicate
        ("Làm sao học tốt?", ""),  # empty/null target
        ("Câu hỏi 1 là gì?", "Ý nghĩa câu hỏi 1?"),  # exact duplicate pair
    ]
    test_pairs = [
        ("Câu hỏi 1 là gì?", "Câu hỏi test khác?"),  # overlaps with train
        ("Câu test hoàn toàn mới là câu rất dài có nhiều từ?", "Diễn giải mới?"),
    ]

    report = compute_eda_stats(train_pairs, test_pairs, dataset_name="SCM-LAB/ViQP")

    assert isinstance(report, EdaReport)
    assert report.train.num_rows == 5
    assert report.train.num_empty_or_null == 1
    assert report.train.num_self_duplicates == 1
    assert report.train.num_exact_pair_duplicates == 1
    assert report.train.num_reverse_duplicates == 1

    assert report.test.num_rows == 2
    assert report.train_test_question_overlap == 1
    assert report.train_test_overlap_ratio == pytest.approx(0.25)
    assert report.train.token_length_p50 > 0
    assert report.train.token_length_p95 >= report.train.token_length_p50
    assert report.train.token_length_p99 >= report.train.token_length_p95


def test_compute_eda_stats_handles_empty_splits() -> None:
    report = compute_eda_stats([], [], dataset_name="empty")

    assert report.train.num_rows == 0
    assert report.train.token_length_p50 == 0.0
    assert report.train_test_question_overlap == 0
    assert report.train_test_overlap_ratio == 0.0


def test_render_eda_markdown_contains_key_sections_and_writes_file(tmp_path: Path) -> None:
    report = compute_eda_stats(
        [("Hỏi A?", "Đáp án A?")],
        [("Hỏi B?", "Đáp án B?")],
        dataset_name="SCM-LAB/ViQP",
        source_column="source",
        target_column="target",
    )

    md = render_eda_markdown(report)
    out_file = tmp_path / "viqp_eda_report.md"
    out_file.write_text(md, encoding="utf-8")

    content = out_file.read_text(encoding="utf-8")
    assert "SCM-LAB/ViQP" in content
    assert "source" in content
    assert "target" in content
    assert "Train" in content
    assert "Test" in content
    assert "Overlap" in content
    assert "| Chỉ số | Giá trị |\n| :--- | ---: |" in content


def test_infer_pair_columns_falls_back_when_all_columns_are_meta_names() -> None:
    assert infer_pair_columns(["id", "label"], "question", "paraphrase") == ("id", "label")


def test_compute_eda_stats_handles_none_values_and_repeated_self_duplicates() -> None:
    train_pairs = [
        (None, "Hợp lệ?"),
        ("C?", "C?"),
        ("C?", "C?"),
    ]
    report = compute_eda_stats(train_pairs, [])
    assert report.train.num_rows == 3
    assert report.train.num_empty_or_null == 1
    assert report.train.num_self_duplicates == 2
    assert report.train.num_exact_pair_duplicates == 1


def test_run_eda_end_to_end_with_mocked_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types

    import yaml

    from src.eda import run_eda

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "dataset": {
                    "name": "fake/viqp",
                    "source_column": "source",
                    "target_column": "target",
                    "val_ratio": 0.2,
                    "hard_negatives_per_positive": 1,
                    "eval_negatives_per_positive": 1,
                    "eval_hard_negative_ratio": 0.5,
                    "bm25_top_k": 5,
                    "bm25_skip_top_n": 0,
                    "processed_dir": str(tmp_path / "proc"),
                },
                "preprocessing": {
                    "use_word_segmentation": False,
                    "lowercase": False,
                    "prefix": "",
                    "tokenizer_backend": "auto",
                },
                "model": {
                    "backbone_name": "bkai-foundation-models/vietnamese-bi-encoder",
                    "max_seq_length": 128,
                    "output_dir": str(tmp_path / "out"),
                    "best_model_dir": str(tmp_path / "best"),
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 8,
                    "mini_batch_size": 4,
                    "learning_rate": 2e-5,
                    "warmup_ratio": 0.1,
                    "weight_decay": 0.01,
                    "bf16": False,
                    "fp16": False,
                    "eval_steps": 10,
                    "save_total_limit": 1,
                },
                "evaluation": {
                    "batch_size": 8,
                    "threshold_path": str(tmp_path / "threshold.json"),
                    "reports_dir": str(tmp_path / "reports"),
                    "retrieval_ks": [1, 5],
                    "error_sample_size": 5,
                },
                "indexing": {"index_dir": str(tmp_path / "idx"), "default_top_k": 5},
            }
        ),
        encoding="utf-8",
    )

    class _FakeSplit:
        column_names = ["source", "target"]

        def __init__(self, rows: dict[str, list[str]]) -> None:
            self._rows = rows

        def __getitem__(self, key: str) -> list[str]:
            return self._rows[key]

    fake_ds = {
        "train": _FakeSplit({"source": ["Hỏi 1?"], "target": ["Đáp 1?"]}),
        "test": _FakeSplit({"source": ["Hỏi 2?"], "target": ["Đáp 2?"]}),
    }
    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = lambda name: fake_ds
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    out_dir = tmp_path / "eda_out"
    report = run_eda(cfg_path, out_dir)
    assert report.train.num_rows == 1
    assert (out_dir / "viqp_eda_report.md").is_file()
    assert (out_dir / "viqp_eda_summary.json").is_file()
