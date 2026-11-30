from __future__ import annotations

import json
from pathlib import Path

from src.config import PreprocessingConfig
from src.eval_hard_pairs import evaluate_hard_pairs, load_hard_pairs_records
from src.preprocessing import TextPreprocessor
from tests.conftest import FakeCrossEncoder

EXPECTED_CATEGORIES = {
    "negation",
    "time",
    "quantity",
    "condition",
    "scope",
    "role_permutation",
}


def test_hard_pairs_dataset_structure_and_weakness_coverage() -> None:
    path = Path("data/hard_pairs.json")
    raw = json.loads(path.read_text(encoding="utf-8"))

    for required_split in ("train", "validation", "test", "examples"):
        assert required_split in raw
        assert len(raw[required_split]) > 0

    assert len(raw["test"]) >= 40

    seen_pairs: set[tuple[str, str]] = set()
    for split_name in ("train", "validation", "test"):
        cats_in_split: set[str] = set()
        for row in raw[split_name]:
            assert len(row) == 4
            cat, anchor, pos, neg = (str(item).strip() for item in row)
            assert cat in EXPECTED_CATEGORIES
            assert anchor and pos and neg
            assert anchor != pos
            assert anchor != neg
            assert pos != neg
            cats_in_split.add(cat)
            assert (anchor, pos) not in seen_pairs
            assert (anchor, neg) not in seen_pairs
            seen_pairs.add((anchor, pos))
            seen_pairs.add((anchor, neg))
        assert cats_in_split == EXPECTED_CATEGORIES


def test_evaluate_hard_pairs_with_fake_cross_encoder() -> None:
    records = load_hard_pairs_records("data/hard_pairs.json", splits=["test"])
    assert len(records) >= 80

    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )
    ce = FakeCrossEncoder(threshold=0.5, preprocessor=preprocessor)
    summary = evaluate_hard_pairs(ce, preprocessor, records)

    assert summary["total"] == len(records)
    assert set(summary["by_category"].keys()) == EXPECTED_CATEGORIES
    assert set(summary["by_split"].keys()) == {"test"}
    assert 0.0 <= summary["accuracy"] <= 1.0
