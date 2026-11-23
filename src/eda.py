from __future__ import annotations

import argparse
import json
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.config import load_config

_COMMON_PAIR_ALIASES: tuple[tuple[str, str], ...] = (
    ("question", "paraphrase"),
    ("source", "target"),
    ("input_text", "target_text"),
    ("question1", "question2"),
    ("text1", "text2"),
    ("sentence1", "sentence2"),
    ("original", "paraphrase"),
    ("src", "tgt"),
)
_IGNORED_META_COLUMNS = frozenset({"id", "idx", "index", "label", "split"})


@dataclass(frozen=True)
class SplitEdaStats:
    """Summary statistics for a single dataset split."""

    num_rows: int
    num_valid_pairs: int
    num_unique_questions: int
    num_empty_or_null: int
    num_self_duplicates: int
    num_exact_pair_duplicates: int
    num_reverse_duplicates: int
    token_length_min: int
    token_length_mean: float
    token_length_p50: float
    token_length_p95: float
    token_length_p99: float
    token_length_max: int


@dataclass(frozen=True)
class EdaReport:
    """Combined EDA report comparing train and test splits."""

    dataset_name: str
    source_column: str
    target_column: str
    train: SplitEdaStats
    test: SplitEdaStats
    train_test_question_overlap: int
    train_test_overlap_ratio: float


def _normalize_basic(text: object) -> str:
    if text is None:
        return ""
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def infer_pair_columns(
    columns: Sequence[str],
    preferred_source: str = "question",
    preferred_target: str = "paraphrase",
) -> tuple[str, str]:
    """Infer the (source, target) question columns from a dataset's column list."""
    if len(columns) < 2:
        raise ValueError(f"Expected at least 2 columns in dataset, got {list(columns)}")

    col_set = set(columns)
    if (
        preferred_source in col_set
        and preferred_target in col_set
        and preferred_source != preferred_target
    ):
        return preferred_source, preferred_target

    for src_alias, tgt_alias in _COMMON_PAIR_ALIASES:
        if src_alias in col_set and tgt_alias in col_set:
            return src_alias, tgt_alias

    candidates = [col for col in columns if col.lower() not in _IGNORED_META_COLUMNS]
    if len(candidates) >= 2:
        return candidates[0], candidates[1]
    return columns[0], columns[1]


def _analyze_split(pairs: Iterable[tuple[object, object]]) -> tuple[SplitEdaStats, set[str]]:
    num_rows = 0
    num_valid_pairs = 0
    num_empty_or_null = 0
    num_self_duplicates = 0
    num_exact_pair_duplicates = 0
    num_reverse_duplicates = 0

    seen_directed: set[tuple[str, str]] = set()
    unique_questions: set[str] = set()
    token_lengths: list[int] = []

    for raw_src, raw_tgt in pairs:
        num_rows += 1
        src = _normalize_basic(raw_src)
        tgt = _normalize_basic(raw_tgt)

        if not src or not tgt:
            num_empty_or_null += 1
            continue

        num_valid_pairs += 1
        unique_questions.add(src)
        unique_questions.add(tgt)
        token_lengths.append(len(src.split()))
        token_lengths.append(len(tgt.split()))

        if src == tgt:
            num_self_duplicates += 1
            if (src, tgt) in seen_directed:
                num_exact_pair_duplicates += 1
            seen_directed.add((src, tgt))
            continue

        pair = (src, tgt)
        if pair in seen_directed:
            num_exact_pair_duplicates += 1
        elif (tgt, src) in seen_directed:
            num_reverse_duplicates += 1
        seen_directed.add(pair)

    if token_lengths:
        arr = np.asarray(token_lengths, dtype=np.float64)
        t_min = int(arr.min())
        t_mean = float(arr.mean())
        t_p50 = float(np.percentile(arr, 50))
        t_p95 = float(np.percentile(arr, 95))
        t_p99 = float(np.percentile(arr, 99))
        t_max = int(arr.max())
    else:
        t_min = t_max = 0
        t_mean = t_p50 = t_p95 = t_p99 = 0.0

    stats = SplitEdaStats(
        num_rows=num_rows,
        num_valid_pairs=num_valid_pairs,
        num_unique_questions=len(unique_questions),
        num_empty_or_null=num_empty_or_null,
        num_self_duplicates=num_self_duplicates,
        num_exact_pair_duplicates=num_exact_pair_duplicates,
        num_reverse_duplicates=num_reverse_duplicates,
        token_length_min=t_min,
        token_length_mean=t_mean,
        token_length_p50=t_p50,
        token_length_p95=t_p95,
        token_length_p99=t_p99,
        token_length_max=t_max,
    )
    return stats, unique_questions


def compute_eda_stats(
    train_pairs: Iterable[tuple[object, object]],
    test_pairs: Iterable[tuple[object, object]],
    dataset_name: str = "SCM-LAB/ViQP",
    source_column: str = "question",
    target_column: str = "paraphrase",
) -> EdaReport:
    """Compute EDA statistics and cross-split leakage metrics for question pairs."""
    train_stats, train_questions = _analyze_split(train_pairs)
    test_stats, test_questions = _analyze_split(test_pairs)

    overlap = len(train_questions & test_questions)
    overlap_ratio = overlap / len(test_questions) if test_questions else 0.0

    return EdaReport(
        dataset_name=dataset_name,
        source_column=source_column,
        target_column=target_column,
        train=train_stats,
        test=test_stats,
        train_test_question_overlap=overlap,
        train_test_overlap_ratio=overlap_ratio,
    )


def _format_split_table(name: str, stats: SplitEdaStats) -> str:
    return "\n".join(
        [
            f"### {name} Split",
            "",
            "| Chỉ số | Giá trị |",
            "| :--- | ---: |",
            f"| Tổng số dòng | {stats.num_rows:,} |",
            f"| Số cặp hợp lệ | {stats.num_valid_pairs:,} |",
            f"| Số câu hỏi duy nhất | {stats.num_unique_questions:,} |",
            f"| Dòng rỗng / null | {stats.num_empty_or_null:,} |",
            f"| Cặp tự trùng (`q1 == q2`) | {stats.num_self_duplicates:,} |",
            f"| Cặp trùng hoàn toàn | {stats.num_exact_pair_duplicates:,} |",
            f"| Cặp đảo chiều (`(q2, q1)`) | {stats.num_reverse_duplicates:,} |",
            f"| Độ dài từ (min / mean / max) | {stats.token_length_min} / "
            f"{stats.token_length_mean:.2f} / {stats.token_length_max} |",
            f"| Độ dài từ (p50 / p95 / p99) | {stats.token_length_p50:.1f} / "
            f"{stats.token_length_p95:.1f} / {stats.token_length_p99:.1f} |",
        ]
    )


def render_eda_markdown(report: EdaReport) -> str:
    """Render an EdaReport into a readable Markdown summary."""
    return (
        "\n\n".join(
            [
                f"# Báo cáo EDA Bộ dữ liệu `{report.dataset_name}`",
                "## 1. Cấu trúc cột phát hiện",
                f"- **Source column:** `{report.source_column}`\n"
                f"- **Target column:** `{report.target_column}`",
                "## 2. Thống kê từng tập dữ liệu",
                _format_split_table("Train", report.train),
                _format_split_table("Test", report.test),
                "## 3. Kiểm tra rò rỉ giữa Train và Test (Overlap)",
                "\n".join(
                    [
                        "| Chỉ số | Giá trị |",
                        "| :--- | ---: |",
                        f"| Câu hỏi trùng giữa Train và Test | "
                        f"{report.train_test_question_overlap:,} |",
                        f"| Tỷ lệ trên câu hỏi Test duy nhất | "
                        f"{report.train_test_overlap_ratio:.2%} |",
                    ]
                ),
            ]
        )
        + "\n"
    )


def run_eda(config_path: str | Path, output_dir: str | Path) -> EdaReport:
    """Load the configured Hugging Face dataset, compute EDA, and write report files."""
    from datasets import load_dataset

    cfg = load_config(config_path)
    ds = load_dataset(cfg.dataset.name)

    train_split = ds["train"]
    test_split = ds["test"]
    src_col, tgt_col = infer_pair_columns(
        list(train_split.column_names),
        preferred_source=cfg.dataset.source_column,
        preferred_target=cfg.dataset.target_column,
    )

    train_pairs = zip(train_split[src_col], train_split[tgt_col], strict=True)
    test_pairs = zip(test_split[src_col], test_split[tgt_col], strict=True)

    report = compute_eda_stats(
        train_pairs=train_pairs,
        test_pairs=test_pairs,
        dataset_name=cfg.dataset.name,
        source_column=src_col,
        target_column=tgt_col,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "viqp_eda_report.md").write_text(render_eda_markdown(report), encoding="utf-8")
    (out_path / "viqp_eda_summary.json").write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on SCM-LAB/ViQP dataset.")
    parser.add_argument(
        "--config",
        default="configs/train_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/eda",
        help="Directory to write EDA markdown and JSON reports.",
    )
    args = parser.parse_args()
    report = run_eda(args.config, args.output_dir)
    print(
        f"EDA complete for {report.dataset_name} "
        f"(columns: {report.source_column}, {report.target_column}; "
        f"train={report.train.num_rows}, test={report.test.num_rows}, "
        f"overlap={report.train_test_question_overlap})"
    )


if __name__ == "__main__":
    main()
