from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.config import load_config
from src.evaluate import compute_pairwise_cosine_scores, find_best_threshold
from src.inference import DuplicateDetector
from src.pair_verifier import PairFeatureEncoder, PairVerifier, verifier_fingerprint
from src.preprocessing import TextPreprocessor

_SPLITS = ("train", "validation", "test", "examples")


@dataclass(frozen=True)
class LabeledPair:
    category: str
    raw: tuple[str, str]
    processed: tuple[str, str]
    label: int


def load_pairs(path: Path, preprocessor: TextPreprocessor) -> dict[str, list[LabeledPair]]:
    """Read grouped examples and reject sentence overlap across splits."""
    groups = json.loads(path.read_text(encoding="utf-8"))
    splits: dict[str, list[LabeledPair]] = {}
    seen: set[str] = set()
    for split in _SPLITS:
        pairs = []
        questions: set[str] = set()
        for category, anchor, same, different in groups[split]:
            first, positive, negative = preprocessor.process_batch((anchor, same, different))
            if not all((first, positive, negative)) or negative in (first, positive):
                raise ValueError(f"Invalid labeled pair in {split}: {anchor!r}")
            questions.update((first, positive, negative))
            pairs.append(LabeledPair(category, (anchor, same), (first, positive), 1))
            pairs.append(LabeledPair(category, (anchor, different), (first, negative), 0))
        if not pairs:
            raise ValueError(f"Empty split: {split}")
        if questions & seen:
            raise ValueError(f"Sentence overlap in split: {split}")
        seen.update(questions)
        splits[split] = pairs
    return splits


def _metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[int, int, float]:
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    return tp, fp, 2 * tp / (tp + fp + int(np.sum(labels)))


def _report(
    splits: dict[str, list[LabeledPair]],
    baseline: dict[str, np.ndarray],
    verified: dict[str, np.ndarray],
    baseline_threshold: float,
    verifier_threshold: float,
) -> str:
    test = splits["test"]
    categories = np.asarray([pair.category for pair in test])
    labels = np.asarray([pair.label for pair in test])
    lines = [
        "# Xác minh cặp câu hỏi khó",
        "",
        "Các cặp tiếng Việt được biên soạn cho lần thử này. Tập ví dụ được giữ riêng.",
        "Kết quả chỉ mô tả tập thử nhỏ. Ngưỡng SBERT lấy từ validation ViQP.",
        "Ngưỡng bộ xác minh lấy từ validation của tập cặp khó.",
        "",
        f"- Số cặp train / validation / test: {len(splits['train'])} / "
        f"{len(splits['validation'])} / {len(test)}",
        f"- Ngưỡng SBERT / bộ xác minh: {baseline_threshold:.4f} / {verifier_threshold:.4f}",
        "",
        "| Nhóm | SBERT báo trùng nhầm | Xác minh báo trùng nhầm | SBERT tìm đúng cặp trùng | "
        "Xác minh tìm đúng cặp trùng | F1 SBERT | F1 xác minh |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for category in ("Tất cả", *sorted(set(categories))):
        mask = np.ones(len(test), dtype=bool) if category == "Tất cả" else categories == category
        group_labels = labels[mask]
        positives = int(np.sum(group_labels))
        negatives = len(group_labels) - positives
        tp_base, fp_base, f1_base = _metrics(
            group_labels, baseline["test"][mask], baseline_threshold
        )
        tp_new, fp_new, f1_new = _metrics(group_labels, verified["test"][mask], verifier_threshold)
        lines.append(
            f"| {category} | {fp_base}/{negatives} | {fp_new}/{negatives} | "
            f"{tp_base}/{positives} | {tp_new}/{positives} | {f1_base:.4f} | {f1_new:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Cặp ví dụ",
            "",
            "| Câu 1 | Câu 2 | Nhãn mong đợi | SBERT | Xác minh |",
            "| --- | --- | --- | ---: | ---: |",
        ]
    )
    for pair, base, new in zip(
        splits["examples"], baseline["examples"], verified["examples"], strict=True
    ):
        lines.append(
            f"| {pair.raw[0]} | {pair.raw[1]} | {'Trùng' if pair.label else 'Khác'} | "
            f"{base:.4f} {'trùng' if base >= baseline_threshold else 'khác'} | "
            f"{new:.4f} {'trùng' if new >= verifier_threshold else 'khác'} |"
        )
    return "\n".join(lines) + "\n"


def train_pair_verifier(config_path: Path, data: Path, output: Path, report: Path) -> None:
    import torch

    cfg = load_config(config_path)
    checkpoint = Path(cfg.model.best_model_dir)
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"Local model checkpoint not found: {checkpoint}")
    if not torch.cuda.is_available():
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    detector = DuplicateDetector.from_config(config_path, load_index=False, load_verifier=False)
    splits = load_pairs(data, detector.preprocessor)
    feature_encoder = PairFeatureEncoder(detector.encoder)
    fingerprint = verifier_fingerprint(
        checkpoint, detector.preprocessor, feature_encoder.max_length
    )
    baseline = {}
    for split in ("test", "examples"):
        first, second = zip(*(pair.processed for pair in splits[split]), strict=True)
        baseline[split] = compute_pairwise_cosine_scores(detector.encoder, first, second)

    print("Fitting pair classifier on the frozen local checkpoint.", flush=True)
    train_pairs = [pair.processed for pair in splits["train"]]
    classifier = LogisticRegression(C=10.0, random_state=cfg.seed)
    classifier.fit(feature_encoder.encode(train_pairs), [pair.label for pair in splits["train"]])
    verifier = PairVerifier(
        feature_encoder, classifier.coef_[0], float(classifier.intercept_[0]), 0.5
    )
    val_scores = verifier.predict([pair.processed for pair in splits["validation"]])
    threshold, _ = find_best_threshold(val_scores, [pair.label for pair in splits["validation"]])
    lower = val_scores[val_scores < threshold]
    if lower.size:
        threshold = float((lower.max() + threshold) / 2)
    verifier = replace(verifier, threshold=threshold)

    verified = {
        split: verifier.predict([pair.processed for pair in splits[split]])
        for split in ("test", "examples")
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        _report(splits, baseline, verified, detector.threshold, threshold), encoding="utf-8"
    )
    verifier.write(output, fingerprint)
    print(f"Pair verifier: {output}\nReport: {report}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the Vietnamese pair verifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_config.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/hard_pairs.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/pair_verifier.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/pair_verifier.md"))
    args = parser.parse_args(argv)
    train_pair_verifier(args.config, args.data, args.output, args.report)


if __name__ == "__main__":
    main()
