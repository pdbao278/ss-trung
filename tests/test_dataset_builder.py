from __future__ import annotations

import pandas as pd
import pytest

from src.config import DatasetConfig, PreprocessingConfig
from src.dataset_builder import (
    assign_clusters,
    build_datasets_from_pairs,
    deduplicate_undirected_pairs,
    mine_bm25_hard_negatives,
    split_clusters,
)
from src.preprocessing import TextPreprocessor


def _make_preprocessor(use_seg: bool = False) -> TextPreprocessor:
    return TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=use_seg,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )


def _make_dataset_config(tmp_path_str: str = "data/processed") -> DatasetConfig:
    return DatasetConfig(
        name="SCM-LAB/ViQP",
        source_column="source",
        target_column="target",
        val_ratio=0.25,
        hard_negatives_per_positive=1,
        eval_negatives_per_positive=1,
        eval_hard_negative_ratio=0.5,
        bm25_top_k=10,
        bm25_skip_top_n=0,
        processed_dir=tmp_path_str,
    )


def test_deduplicate_undirected_pairs_removes_self_empty_and_reverse_duplicates() -> None:
    prep = _make_preprocessor()
    raw_pairs = [
        ("Hỏi A là gì?", "A nghĩa là gì?"),
        ("A nghĩa là gì?", "Hỏi A là gì?"),  # reverse duplicate
        ("Hỏi A là gì?", "  A nghĩa là gì? "),  # whitespace duplicate
        ("Giống nhau?", "Giống nhau?"),  # self duplicate
        ("Hợp lệ?", ""),  # empty
    ]

    cleaned = deduplicate_undirected_pairs(raw_pairs, prep)
    assert cleaned == [("Hỏi A là gì?", "A nghĩa là gì?")]


def test_assign_clusters_merges_transitive_components_into_same_cluster() -> None:
    pairs = [
        ("Q1", "Q2"),
        ("Q2", "Q3"),  # transitive: Q1, Q2, Q3 belong together
        ("Q4", "Q5"),
    ]
    q_to_cluster = assign_clusters(pairs)

    assert q_to_cluster["Q1"] == q_to_cluster["Q2"] == q_to_cluster["Q3"]
    assert q_to_cluster["Q4"] == q_to_cluster["Q5"]
    assert q_to_cluster["Q1"] != q_to_cluster["Q4"]


def test_split_clusters_is_deterministic_and_disjoint() -> None:
    cluster_ids = [0, 1, 2, 3, 4, 5, 6, 7]
    train_1, val_1 = split_clusters(cluster_ids, val_ratio=0.25, seed=42)
    train_2, val_2 = split_clusters(cluster_ids, val_ratio=0.25, seed=42)

    assert train_1 == train_2
    assert val_1 == val_2
    assert train_1.isdisjoint(val_1)
    assert train_1 | val_1 == set(cluster_ids)
    assert len(val_1) == 2


def test_mine_bm25_hard_negatives_never_returns_same_cluster_and_prefers_lexical_overlap() -> None:
    questions = [
        "Giá điện thoại iPhone 15 tại Hà Nội bao nhiêu?",  # cluster 0
        "Chi phí mua iPhone 15 ở Hà Nội là mấy?",  # cluster 0 (paraphrase)
        "Giá điện thoại iPhone 16 tại Hà Nội bao nhiêu?",  # cluster 1 (hard negative!)
        "Thủ tục đăng ký hộ chiếu trực tuyến như thế nào?",  # cluster 2 (unrelated)
    ]
    clusters = {
        questions[0]: 0,
        questions[1]: 0,
        questions[2]: 1,
        questions[3]: 2,
    }
    tokenized = {q: q.lower().split() for q in questions}

    negatives = mine_bm25_hard_negatives(
        anchors=[questions[0]],
        questions=questions,
        question_to_cluster=clusters,
        tokenized_questions=tokenized,
        num_negatives=1,
        bm25_top_k=5,
        bm25_skip_top_n=0,
        seed=42,
    )

    assert len(negatives[questions[0]]) == 1
    chosen = negatives[questions[0]][0]
    assert clusters[chosen] != clusters[questions[0]]
    assert chosen == questions[2]


def test_build_datasets_from_pairs_enforces_zero_leakage_and_valid_negatives(tmp_path) -> None:
    prep = _make_preprocessor()
    cfg = _make_dataset_config(str(tmp_path))

    # 6 distinct clusters in train, 2 distinct clusters in test, plus 1 leaked pair in train
    raw_train = [
        ("Học Python cơ bản ở đâu?", "Nên bắt đầu học Python từ đâu?"),
        ("Nên bắt đầu học Python từ đâu?", "Học Python cơ bản ở đâu?"),  # reverse
        ("Học Java cơ bản ở đâu?", "Nên bắt đầu học Java từ đâu?"),
        ("Cách nấu phở bò Hà Nội ngon?", "Công thức nấu phở bò chuẩn vị?"),
        ("Cách nấu bún bò Huế ngon?", "Công thức nấu bún bò chuẩn vị?"),
        ("Giá vé máy bay đi Đà Nẵng?", "Vé máy bay tới Đà Nẵng bao nhiêu tiền?"),
        ("Giá vé tàu hỏa đi Đà Nẵng?", "Vé tàu tới Đà Nẵng bao nhiêu tiền?"),
        ("Câu bị rò rỉ từ test?", "Diễn giải bị rò rỉ?"),  # overlaps with test -> must be removed
    ]
    raw_test = [
        ("Câu bị rò rỉ từ test?", "Câu test không trùng?"),
        ("Thủ đô của Việt Nam là gì?", "Thành phố nào là thủ đô Việt Nam?"),
        ("Thủ đô của Nhật Bản là gì?", "Thành phố nào là thủ đô Nhật Bản?"),
    ]

    bundle = build_datasets_from_pairs(
        raw_train_pairs=raw_train,
        raw_test_pairs=raw_test,
        dataset_cfg=cfg,
        preprocessor=prep,
        seed=42,
    )

    train_df: pd.DataFrame = bundle.train_triplets
    val_df: pd.DataFrame = bundle.val_pairs
    test_df: pd.DataFrame = bundle.test_pairs
    corpus_df: pd.DataFrame = bundle.corpus

    assert not train_df.empty
    assert not val_df.empty
    assert not test_df.empty

    # 1. Zero question overlap across train, val, and test
    train_qs = set(corpus_df.loc[corpus_df["split"] == "train", "raw_text"])
    val_qs = set(corpus_df.loc[corpus_df["split"] == "val", "raw_text"])
    test_qs = set(corpus_df.loc[corpus_df["split"] == "test", "raw_text"])

    assert train_qs.isdisjoint(val_qs)
    assert train_qs.isdisjoint(test_qs)
    assert val_qs.isdisjoint(test_qs)

    # 2. Zero same-cluster negatives in train triplets
    q_to_cluster = dict(zip(corpus_df["raw_text"], corpus_df["cluster_id"], strict=True))
    for _, row in train_df.iterrows():
        assert q_to_cluster[row["raw_anchor"]] == q_to_cluster[row["raw_positive"]]
        assert q_to_cluster[row["raw_anchor"]] != q_to_cluster[row["raw_negative"]]

    # 3. Balanced val & test pairs with exact cluster semantics
    for eval_df in (val_df, test_df):
        assert set(eval_df["label"]) == {0, 1}
        pos_rows = eval_df[eval_df["label"] == 1]
        neg_rows = eval_df[eval_df["label"] == 0]
        assert len(pos_rows) > 0
        assert len(neg_rows) > 0
        assert (pos_rows["cluster_id_1"] == pos_rows["cluster_id_2"]).all()
        assert (neg_rows["cluster_id_1"] != neg_rows["cluster_id_2"]).all()


def test_mine_bm25_hard_negatives_raises_with_single_cluster() -> None:
    questions = ["Q1", "Q2"]
    with pytest.raises(ValueError, match="at least 2 distinct clusters"):
        mine_bm25_hard_negatives(
            anchors=["Q1"],
            questions=questions,
            question_to_cluster={"Q1": 0, "Q2": 0},
            tokenized_questions={"Q1": ["q1"], "Q2": ["q2"]},
            num_negatives=1,
            bm25_top_k=5,
            bm25_skip_top_n=0,
            seed=42,
        )


def test_build_datasets_saves_and_reloads_parquet_files(tmp_path) -> None:
    prep = _make_preprocessor()
    cfg = _make_dataset_config(str(tmp_path))

    raw_train = [
        ("Học Python ở đâu?", "Bắt đầu học Python thế nào?"),
        ("Học Java ở đâu?", "Bắt đầu học Java thế nào?"),
        ("Học Rust ở đâu?", "Bắt đầu học Rust thế nào?"),
        ("Nấu phở bò thế nào?", "Cách làm phở bò ngon?"),
        ("Nấu bún chả thế nào?", "Cách làm bún chả ngon?"),
        ("Nấu bánh cuốn thế nào?", "Cách làm bánh cuốn ngon?"),
        ("Giá vé máy bay đi Huế?", "Vé máy bay tới Huế bao nhiêu?"),
        ("Giá vé tàu đi Huế?", "Vé tàu tới Huế bao nhiêu?"),
    ]
    raw_test = [
        ("Thời tiết Hà Nội hôm nay?", "Hôm nay Hà Nội nắng hay mưa?"),
        ("Thời tiết Sài Gòn hôm nay?", "Hôm nay TP HCM nắng hay mưa?"),
    ]

    bundle = build_datasets_from_pairs(raw_train, raw_test, cfg, prep, seed=42)
    bundle.save(tmp_path)

    for filename in (
        "train_triplets.parquet",
        "val_pairs.parquet",
        "test_pairs.parquet",
        "corpus.parquet",
    ):
        path = tmp_path / filename
        assert path.is_file()
        assert len(pd.read_parquet(path)) > 0

    # With eval_hard_negative_ratio=0.5, both hard_bm25 and random negatives should appear
    test_types = set(bundle.test_pairs["pair_type"])
    assert {"positive", "hard_bm25", "random"}.issubset(test_types)


def test_mine_bm25_hard_negatives_strictly_skips_top_n_even_when_pool_is_small() -> None:
    questions = [
        "Giá điện thoại iPhone 15 tại Hà Nội?",  # cluster 0
        "Chi phí iPhone 15 Hà Nội?",  # cluster 0
        "Giá điện thoại iPhone 15 tại Đà Nẵng?",  # cluster 1 (top-1 cross-cluster BM25 match!)
        "Cách nấu phở bò truyền thống?",  # cluster 2 (0 lexical overlap with anchor)
    ]
    clusters = {questions[0]: 0, questions[1]: 0, questions[2]: 1, questions[3]: 2}
    tokenized = {q: q.lower().split() for q in questions}

    negatives = mine_bm25_hard_negatives(
        anchors=[questions[0]],
        questions=questions,
        question_to_cluster=clusters,
        tokenized_questions=tokenized,
        num_negatives=1,
        bm25_top_k=5,
        bm25_skip_top_n=1,
        seed=42,
    )

    # Top-1 BM25 match (questions[2]) must be skipped when bm25_skip_top_n=1
    assert negatives[questions[0]] == [questions[3]]


def test_mine_bm25_hard_negatives_returns_empty_lists_when_num_negatives_zero() -> None:
    assert mine_bm25_hard_negatives(["Q1"], ["Q1"], {"Q1": 0}, {"Q1": ["q1"]}, 0, 5, 0, 42) == {
        "Q1": []
    }


def test_split_clusters_raises_with_fewer_than_two_clusters() -> None:
    with pytest.raises(ValueError, match="at least 2 clusters"):
        split_clusters([0, 0], val_ratio=0.2, seed=42)


def test_build_datasets_without_hard_negatives_outputs_pair_columns(tmp_path) -> None:
    prep = _make_preprocessor()
    cfg = DatasetConfig(
        name="SCM-LAB/ViQP",
        source_column="source",
        target_column="target",
        val_ratio=0.35,
        hard_negatives_per_positive=0,
        eval_negatives_per_positive=1,
        eval_hard_negative_ratio=0.0,
        bm25_top_k=5,
        bm25_skip_top_n=0,
        processed_dir=str(tmp_path),
    )
    raw_train = [
        ("Câu A1?", "Câu A2?"),
        ("Câu B1?", "Câu B2?"),
        ("Câu C1?", "Câu C2?"),
        ("Câu D1?", "Câu D2?"),
        ("Câu E1?", "Câu E2?"),
        ("Câu F1?", "Câu F2?"),
    ]
    raw_test = [
        ("Câu T1?", "Câu T2?"),
        ("Câu U1?", "Câu U2?"),
    ]

    bundle = build_datasets_from_pairs(raw_train, raw_test, cfg, prep, seed=42)
    assert list(bundle.train_triplets.columns) == [
        "anchor",
        "positive",
        "raw_anchor",
        "raw_positive",
        "cluster_id",
    ]
    assert set(bundle.test_pairs["pair_type"]) == {"positive", "random"}


def test_train_triplets_diversifies_hard_negatives_across_shared_anchor(tmp_path) -> None:
    prep = _make_preprocessor()
    cfg = DatasetConfig(
        name="SCM-LAB/ViQP",
        source_column="source",
        target_column="target",
        val_ratio=0.15,
        hard_negatives_per_positive=1,
        eval_negatives_per_positive=1,
        eval_hard_negative_ratio=0.5,
        bm25_top_k=10,
        bm25_skip_top_n=0,
        processed_dir=str(tmp_path),
    )
    raw_train = [
        # Cluster 0 has 1 shared anchor with 3 paraphrases
        ("Học lập trình Python ở đâu?", "Nên học lập trình Python từ nguồn nào?"),
        ("Học lập trình Python ở đâu?", "Tìm khóa học lập trình Python ở đâu?"),
        ("Học lập trình Python ở đâu?", "Địa chỉ học lập trình Python uy tín?"),
        # 6 other clusters with varying lexical overlap
        ("Học lập trình Java ở đâu?", "Nên học lập trình Java từ nguồn nào?"),
        ("Học lập trình C++ ở đâu?", "Nên học lập trình C++ từ nguồn nào?"),
        ("Học lập trình Rust ở đâu?", "Nên học lập trình Rust từ nguồn nào?"),
        ("Học lập trình Go ở đâu?", "Nên học lập trình Go từ nguồn nào?"),
        ("Cách nấu phở bò Hà Nội?", "Công thức nấu phở bò chuẩn?"),
        ("Cách nấu bún bò Huế?", "Công thức nấu bún bò chuẩn?"),
    ]
    raw_test = [
        ("Thời tiết Hà Nội hôm nay?", "Hôm nay Hà Nội nắng hay mưa?"),
        ("Thời tiết Đà Nẵng hôm nay?", "Hôm nay Đà Nẵng nắng hay mưa?"),
    ]

    bundle = build_datasets_from_pairs(raw_train, raw_test, cfg, prep, seed=42)
    shared = bundle.train_triplets[
        bundle.train_triplets["raw_anchor"] == "Học lập trình Python ở đâu?"
    ]
    assert len(shared) == 3
    assert shared["raw_negative"].nunique() == 3
