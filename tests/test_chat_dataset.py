from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.chat_dataset import (
    PairExample,
    augment_bidirectional,
    augment_drop_diacritics,
    build_stage2_training_pairs,
    filter_vilexnorm_pairs,
    generate_vilexnorm_hard_negatives,
    load_chat_pairs_jsonl,
    load_standard_hard_pairs,
    load_standard_logic_examples,
    load_viepaws_datasets,
    load_viepaws_split,
    load_vilexnorm_split,
    sample_viqp_stage1_pairs,
    validate_chat_pairs_no_leakage,
)
from src.config import PreprocessingConfig
from src.preprocessing import TextPreprocessor


def _prep(use_seg: bool = False) -> TextPreprocessor:
    return TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=use_seg,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )


def test_load_viepaws_split_and_unseen_marking(tmp_path: Path) -> None:
    train_data = [
        {
            "id": "tr1",
            "sentence1": "Câu A trong train.",
            "sentence2": "Câu B trong train.",
            "label": 1,
            "type": "p",
        },
        {
            "id": "tr2",
            "sentence1": "Câu C trong train.",
            "sentence2": "Câu D khác.",
            "label": 0,
            "type": "np",
        },
    ]
    dev_data = [
        {"id": "dv1", "sentence1": "Dev 1.", "sentence2": "Dev 2.", "label": 1, "type": "p"},
    ]
    test_data = [
        {
            "id": "te1",
            "sentence1": "Câu A trong train.",
            "sentence2": "Câu mới hoàn toàn.",
            "label": 0,
            "type": "np",
        },
        {
            "id": "te2",
            "sentence1": "Câu hoàn toàn mới 1.",
            "sentence2": "Câu hoàn toàn mới 2.",
            "label": 1,
            "type": "p",
        },
    ]

    (tmp_path / "train.json").write_text(
        json.dumps(train_data, ensure_ascii=False), encoding="utf-8"
    )
    (tmp_path / "dev.json").write_text(json.dumps(dev_data, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "test.json").write_text(json.dumps(test_data, ensure_ascii=False), encoding="utf-8")

    splits = load_viepaws_datasets(tmp_path, _prep())
    assert len(splits["train"]) == 2
    assert len(splits["dev"]) == 1
    assert len(splits["test"]) == 2

    assert splits["test"][0].is_unseen is False
    assert splits["test"][1].is_unseen is True


def test_load_viepaws_split_validates_label_and_non_empty(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(
        json.dumps([{"id": "1", "sentence1": "  ", "sentence2": "Valid", "label": 1}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty"):
        load_viepaws_split(bad_file, _prep())

    bad_label = tmp_path / "bad_label.json"
    bad_label.write_text(
        json.dumps([{"id": "1", "sentence1": "A", "sentence2": "B", "label": 2}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="label"):
        load_viepaws_split(bad_label, _prep())


def test_augment_bidirectional_adds_swapped_pairs_and_skips_identical() -> None:
    items = [
        PairExample("1", "Câu 1", "Câu 2", 1, "Câu 1", "Câu 2", "p", True),
        PairExample("2", "Giống nhau", "Giống nhau", 1, "Giống nhau", "Giống nhau", "p", True),
    ]
    aug = augment_bidirectional(items)
    assert len(aug) == 3
    assert (aug[0].sentence1, aug[0].sentence2, aug[0].label) == ("Câu 1", "Câu 2", 1)
    assert (aug[1].sentence1, aug[1].sentence2, aug[1].label) == ("Câu 2", "Câu 1", 1)
    assert (aug[2].sentence1, aug[2].sentence2, aug[2].label) == ("Giống nhau", "Giống nhau", 1)


def test_sample_viqp_stage1_pairs_is_deterministic_and_excludes_forbidden(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "raw_anchor": ["Học Python ở đâu?", "Làm hộ chiếu online?", "Nấu phở bò?"],
            "raw_positive": [
                "Địa điểm học Python?",
                "Thủ tục hộ chiếu trực tuyến?",
                "Cách nấu phở bò?",
            ],
            "raw_negative": ["Học Java ở đâu?", "Làm thẻ căn cước?", "Nấu bún bò Huế?"],
        }
    )
    df.to_parquet(tmp_path / "train_triplets.parquet", index=False)

    prep = _prep()
    forbidden = {prep.clean("Nấu phở bò?")}
    s1 = sample_viqp_stage1_pairs(
        tmp_path,
        prep,
        max_pairs=4,
        seed=42,
        forbidden_clean_sentences=forbidden,
    )
    s2 = sample_viqp_stage1_pairs(
        tmp_path,
        prep,
        max_pairs=4,
        seed=42,
        forbidden_clean_sentences=forbidden,
    )

    assert len(s1) == 4
    assert s1 == s2
    assert sum(1 for x in s1 if x.label == 1) == 2
    assert sum(1 for x in s1 if x.label == 0) == 2
    assert all("Nấu phở bò?" not in {x.raw_sentence1, x.raw_sentence2} for x in s1)


def test_load_standard_hard_pairs_and_logic_examples() -> None:
    prep = _prep()
    hard = load_standard_hard_pairs(Path("data/hard_pairs.json"), prep)
    assert len(hard["test"]) == 30
    assert len(hard["examples"]) == 6

    std_examples = load_standard_logic_examples(prep)
    assert len(std_examples) == 5
    assert sum(1 for x in std_examples if x.label == 1) == 2
    assert sum(1 for x in std_examples if x.label == 0) == 3


def test_filter_vilexnorm_pairs_removes_identical_and_punctuation_only_diffs(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "dev.csv"
    pd.DataFrame(
        {
            "original": ["ko bik", "học phí", "Học phí!!", "đc rùi"],
            "normalized": ["không biết", "học phí", "học phí", "được rồi"],
        }
    ).to_csv(csv_path, index=False)

    prep = _prep()
    direct_kept, direct_stats = filter_vilexnorm_pairs(
        [("ko bik", "không biết"), ("ok!", "ok")], prep
    )
    assert direct_stats.filtered_count == 1
    assert len(direct_kept) == 1

    pairs, stats = load_vilexnorm_split(csv_path, prep)
    assert stats.original_count == 4
    assert stats.filtered_count == 2
    assert len(pairs) == 2
    assert all(p.label == 1 for p in pairs)


def test_real_chat_pairs_dev_and_test_meet_spec_requirements() -> None:
    prep = _prep()
    dev_items = load_chat_pairs_jsonl("data/chat_pairs/dev.jsonl", prep)
    test_items = load_chat_pairs_jsonl("data/chat_pairs/test.jsonl", prep)

    assert 200 <= len(dev_items) <= 300
    assert 300 <= len(test_items) <= 500
    assert sum(1 for x in dev_items if x.label == 1) == len(dev_items) // 2
    assert sum(1 for x in test_items if x.label == 1) == len(test_items) // 2

    train_items = load_viepaws_split("data/ViePAWS/train.json", prep)
    train_clean = {s for item in train_items for s in (item.raw_sentence1, item.raw_sentence2)}
    validate_chat_pairs_no_leakage(dev_items, test_items, train_clean_sentences=train_clean)


def test_generate_vilexnorm_hard_negatives_and_drop_diacritics_are_balanced() -> None:
    prep = _prep()
    pos_pairs = [
        PairExample(
            "v1",
            "chưa đóng hp thì đk môn đc ko?",
            "Chưa đóng học phí thì đăng ký môn được không?",
            1,
            "chưa đóng hp thì đk môn đc ko?",
            "Chưa đóng học phí thì đăng ký môn được không?",
            "vilexnorm",
        ),
        PairExample(
            "v2",
            "mở cửa trc 8h sáng nha",
            "Mở cửa trước 8 giờ sáng nhé",
            1,
            "mở cửa trc 8h sáng nha",
            "Mở cửa trước 8 giờ sáng nhé",
            "vilexnorm",
        ),
        PairExample(
            "v3",
            "tối đa 5 ng tham gia",
            "Tối đa 5 người tham gia",
            1,
            "tối đa 5 ng tham gia",
            "Tối đa 5 người tham gia",
            "vilexnorm",
        ),
    ]
    negs = generate_vilexnorm_hard_negatives(pos_pairs, prep, seed=42, max_negatives=6)
    assert len(negs) >= 3
    assert all(item.label == 0 for item in negs)
    assert any(item.category == "chat_opposition" for item in negs)
    assert any(item.category == "chat_bm25_neg" for item in negs)

    mixed = [*pos_pairs, *negs[:3]]
    aug1 = augment_drop_diacritics(mixed, prep, drop_rate=0.34, seed=42)
    aug2 = augment_drop_diacritics(mixed, prep, drop_rate=0.34, seed=42)
    assert aug1 == aug2
    assert len(aug1) > len(mixed)
    # Both positive and negative labels get accented-dropped variants
    dropped = [x for x in aug1 if x.id.endswith("__nodiac")]
    assert any(x.label == 1 for x in dropped)
    assert any(x.label == 0 for x in dropped)


def test_build_stage2_training_pairs_controls_chat_ratio(tmp_path: Path) -> None:
    prep = _prep()
    viepaws_train = [
        PairExample(
            f"vp_{i}",
            f"Câu chuẩn A {i}",
            f"Câu chuẩn B {i}",
            i % 2,
            f"Câu chuẩn A {i}",
            f"Câu chuẩn B {i}",
            "vp",
        )
        for i in range(40)
    ]
    vilex_pos = [
        PairExample(
            f"vl_{i}",
            f"ko bít câu {i}",
            f"không biết câu {i}",
            1,
            f"ko bít câu {i}",
            f"không biết câu {i}",
            "vilexnorm",
        )
        for i in range(20)
    ]
    pairs, stats = build_stage2_training_pairs(
        viepaws_train=viepaws_train,
        vilexnorm_train_pos=vilex_pos,
        preprocessor=prep,
        chat_ratio=0.25,
        drop_diacritics_rate=0.15,
        bidirectional=True,
        seed=42,
    )
    assert 0.20 <= stats["actual_chat_ratio"] <= 0.30
    assert stats["chat_positives"] > 0 and stats["chat_negatives"] > 0
    assert len(pairs) > len(viepaws_train)
