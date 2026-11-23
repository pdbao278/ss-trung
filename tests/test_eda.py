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
