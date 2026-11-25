from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from src.config import DatasetConfig, load_config
from src.eda import infer_pair_columns
from src.preprocessing import TextPreprocessor


@dataclass(frozen=True)
class DatasetBundle:
    """Processed training triplets, balanced evaluation pairs, and unified corpus."""

    train_triplets: pd.DataFrame
    val_pairs: pd.DataFrame
    test_pairs: pd.DataFrame
    corpus: pd.DataFrame

    def save(self, output_dir: str | Path) -> None:
        """Persist all processed datasets as Parquet files."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        self.train_triplets.to_parquet(out_path / "train_triplets.parquet", index=False)
        self.val_pairs.to_parquet(out_path / "val_pairs.parquet", index=False)
        self.test_pairs.to_parquet(out_path / "test_pairs.parquet", index=False)
        self.corpus.to_parquet(out_path / "corpus.parquet", index=False)


def deduplicate_undirected_pairs(
    raw_pairs: Iterable[tuple[object, object]],
    preprocessor: TextPreprocessor,
) -> list[tuple[str, str]]:
    """Clean text pairs and deduplicate empty, self-identical, and reversed pairs."""
    seen: set[tuple[str, str]] = set()
    cleaned_pairs: list[tuple[str, str]] = []

    for raw_src, raw_tgt in raw_pairs:
        src = preprocessor.clean("" if raw_src is None else str(raw_src))
        tgt = preprocessor.clean("" if raw_tgt is None else str(raw_tgt))
        if not src or not tgt or src == tgt:
            continue

        canonical = (src, tgt) if src <= tgt else (tgt, src)
        if canonical in seen:
            continue
        seen.add(canonical)
        cleaned_pairs.append((src, tgt))

    return cleaned_pairs


def assign_clusters(
    pairs: Sequence[tuple[str, str]],
    start_cluster_id: int = 0,
) -> dict[str, int]:
    """Group transitive paraphrase pairs into deterministic connected-component clusters."""
    graph: nx.Graph[str] = nx.Graph()
    for src, tgt in pairs:
        graph.add_edge(src, tgt)

    components = sorted(
        (sorted(comp) for comp in nx.connected_components(graph)),
        key=lambda comp: comp[0],
    )
    q_to_cluster: dict[str, int] = {}
    for offset, comp in enumerate(components):
        cluster_id = start_cluster_id + offset
        for question in comp:
            q_to_cluster[question] = cluster_id
    return q_to_cluster


def split_clusters(
    cluster_ids: Sequence[int],
    val_ratio: float,
    seed: int,
) -> tuple[set[int], set[int]]:
    """Deterministically partition cluster IDs into disjoint train and val sets."""
    unique_ids = sorted(set(cluster_ids))
    if len(unique_ids) < 2:
        raise ValueError(f"Need at least 2 clusters to split train/val, got {len(unique_ids)}")

    rng = np.random.default_rng(seed)
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)

    n_val = round(len(shuffled) * val_ratio)
    n_val = max(1, min(len(shuffled) - 1, n_val))

    val_clusters = set(shuffled[:n_val])
    train_clusters = set(shuffled[n_val:])
    return train_clusters, val_clusters


def mine_bm25_hard_negatives(
    anchors: Sequence[str],
    questions: Sequence[str],
    question_to_cluster: dict[str, int],
    tokenized_questions: dict[str, list[str]],
    num_negatives: int,
    bm25_top_k: int,
    bm25_skip_top_n: int,
    seed: int,
) -> dict[str, list[str]]:
    """Mine non-cluster BM25 hard negatives for each anchor question."""
    if num_negatives <= 0 or not anchors:
        return {anchor: [] for anchor in anchors}

    unique_clusters = {question_to_cluster[q] for q in questions}
    if len(unique_clusters) < 2:
        raise ValueError("Need at least 2 distinct clusters to sample negative questions.")

    corpus_tokens = [tokenized_questions[q] for q in questions]
    bm25 = BM25Okapi(corpus_tokens)
    rng = np.random.default_rng(seed)

    cluster_to_indices: dict[int, list[int]] = {}
    for idx, q in enumerate(questions):
        cluster_to_indices.setdefault(question_to_cluster[q], []).append(idx)

    total_docs = len(questions)
    results: dict[str, list[str]] = {}

    for anchor in dict.fromkeys(anchors):
        anchor_cluster = question_to_cluster[anchor]
        same_cluster_count = len(cluster_to_indices[anchor_cluster])
        fetch_k = min(total_docs, bm25_top_k + same_cluster_count + bm25_skip_top_n + num_negatives)

        scores = np.asarray(bm25.get_scores(tokenized_questions[anchor]), dtype=np.float64)
        if fetch_k < total_docs:
            candidate_idx = np.argpartition(-scores, fetch_k - 1)[:fetch_k]
            candidate_idx = candidate_idx[np.argsort(-scores[candidate_idx])]
        else:
            candidate_idx = np.argsort(-scores)

        cross_cluster = [
            questions[i]
            for i in candidate_idx
            if question_to_cluster[questions[i]] != anchor_cluster and scores[i] > 0.0
        ]

        skipped = set(cross_cluster[:bm25_skip_top_n]) if bm25_skip_top_n > 0 else set()
        pool = cross_cluster[bm25_skip_top_n : bm25_skip_top_n + bm25_top_k]

        chosen: list[str] = []
        if pool:
            take = min(num_negatives, len(pool))
            chosen.extend(pool[:take])

        if len(chosen) < num_negatives:
            fallback_candidates = [
                q
                for q in questions
                if question_to_cluster[q] != anchor_cluster and q not in chosen and q not in skipped
            ]
            if not fallback_candidates:
                fallback_candidates = [
                    q
                    for q in questions
                    if question_to_cluster[q] != anchor_cluster and q not in chosen
                ]
            if fallback_candidates:
                needed = min(num_negatives - len(chosen), len(fallback_candidates))
                picked = rng.choice(len(fallback_candidates), size=needed, replace=False)
                chosen.extend(fallback_candidates[int(idx)] for idx in picked)

        results[anchor] = chosen[:num_negatives]

    return results


def _sample_random_negatives(
    anchor: str,
    questions: Sequence[str],
    question_to_cluster: dict[str, int],
    exclude: set[str],
    count: int,
    rng: np.random.Generator,
) -> list[str]:
    if count <= 0:
        return []
    anchor_cluster = question_to_cluster[anchor]
    pool = [q for q in questions if question_to_cluster[q] != anchor_cluster and q not in exclude]
    if not pool:
        pool = [q for q in questions if question_to_cluster[q] != anchor_cluster]
    if not pool:
        return []
    replace = len(pool) < count
    picked = rng.choice(len(pool), size=count, replace=replace)
    return [pool[int(idx)] for idx in picked]


def _build_eval_pairs(
    pos_pairs: Sequence[tuple[str, str]],
    split_questions: Sequence[str],
    question_to_cluster: dict[str, int],
    processed_map: dict[str, str],
    tokenized_map: dict[str, list[str]],
    dataset_cfg: DatasetConfig,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    neg_per_pos = dataset_cfg.eval_negatives_per_positive
    total_neg_slots = len(pos_pairs) * neg_per_pos
    target_hard_total = round(total_neg_slots * dataset_cfg.eval_hard_negative_ratio)
    hard_pair_indices: set[int] = set()
    if target_hard_total > 0 and total_neg_slots > 0:
        picked_slots = rng.choice(
            total_neg_slots,
            size=min(target_hard_total, total_neg_slots),
            replace=False,
        )
        hard_pair_indices = set(picked_slots.tolist())

    anchors = [src for src, _ in pos_pairs]
    hard_negs_by_anchor = mine_bm25_hard_negatives(
        anchors=anchors,
        questions=split_questions,
        question_to_cluster=question_to_cluster,
        tokenized_questions=tokenized_map,
        num_negatives=max(neg_per_pos * 5, 5) if target_hard_total > 0 else 0,
        bm25_top_k=dataset_cfg.bm25_top_k,
        bm25_skip_top_n=dataset_cfg.bm25_skip_top_n,
        seed=seed,
    )

    rows: list[dict[str, object]] = []
    seen_neg_edges: set[tuple[str, str]] = set()
    slot_idx = 0

    for src, tgt in pos_pairs:
        rows.append(
            {
                "question1": processed_map[src],
                "question2": processed_map[tgt],
                "raw_question1": src,
                "raw_question2": tgt,
                "label": 1,
                "pair_type": "positive",
                "cluster_id_1": question_to_cluster[src],
                "cluster_id_2": question_to_cluster[tgt],
            }
        )

        hard_needed = 0
        for _ in range(neg_per_pos):
            if slot_idx in hard_pair_indices:
                hard_needed += 1
            slot_idx += 1

        hard_pool = [
            cand
            for cand in hard_negs_by_anchor.get(src, [])
            if (min(src, cand), max(src, cand)) not in seen_neg_edges
        ]
        chosen_hard = hard_pool[:hard_needed]
        for cand in chosen_hard:
            seen_neg_edges.add((min(src, cand), max(src, cand)))
            rows.append(
                {
                    "question1": processed_map[src],
                    "question2": processed_map[cand],
                    "raw_question1": src,
                    "raw_question2": cand,
                    "label": 0,
                    "pair_type": "hard_bm25",
                    "cluster_id_1": question_to_cluster[src],
                    "cluster_id_2": question_to_cluster[cand],
                }
            )

        remaining_neg = neg_per_pos - len(chosen_hard)
        rand_cands = _sample_random_negatives(
            anchor=src,
            questions=split_questions,
            question_to_cluster=question_to_cluster,
            exclude=set(chosen_hard),
            count=remaining_neg,
            rng=rng,
        )
        for cand in rand_cands:
            seen_neg_edges.add((min(src, cand), max(src, cand)))
            rows.append(
                {
                    "question1": processed_map[src],
                    "question2": processed_map[cand],
                    "raw_question1": src,
                    "raw_question2": cand,
                    "label": 0,
                    "pair_type": "random",
                    "cluster_id_1": question_to_cluster[src],
                    "cluster_id_2": question_to_cluster[cand],
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def _build_train_triplets(
    train_pairs: Sequence[tuple[str, str]],
    train_questions: Sequence[str],
    question_to_cluster: dict[str, int],
    processed_map: dict[str, str],
    tokenized_map: dict[str, list[str]],
    dataset_cfg: DatasetConfig,
    seed: int,
) -> pd.DataFrame:
    from collections import Counter

    num_hard = dataset_cfg.hard_negatives_per_positive
    anchors = [src for src, _ in train_pairs]
    anchor_counts = Counter(anchors)
    max_freq = max(anchor_counts.values(), default=1)
    pool_per_anchor = (
        max(num_hard, min(dataset_cfg.bm25_top_k, max_freq * num_hard)) if num_hard > 0 else 0
    )

    hard_negs_by_anchor = (
        mine_bm25_hard_negatives(
            anchors=anchors,
            questions=train_questions,
            question_to_cluster=question_to_cluster,
            tokenized_questions=tokenized_map,
            num_negatives=pool_per_anchor,
            bm25_top_k=dataset_cfg.bm25_top_k,
            bm25_skip_top_n=dataset_cfg.bm25_skip_top_n,
            seed=seed,
        )
        if num_hard > 0
        else {}
    )

    rows: list[dict[str, object]] = []
    anchor_offsets: dict[str, int] = {}
    for src, tgt in train_pairs:
        cluster_id = question_to_cluster[src]
        if num_hard == 0:
            rows.append(
                {
                    "anchor": processed_map[src],
                    "positive": processed_map[tgt],
                    "raw_anchor": src,
                    "raw_positive": tgt,
                    "cluster_id": cluster_id,
                }
            )
            continue

        negs = hard_negs_by_anchor.get(src, [])
        if not negs:
            continue
        start_idx = anchor_offsets.get(src, 0)
        anchor_offsets[src] = start_idx + num_hard
        selected = [negs[(start_idx + offset) % len(negs)] for offset in range(num_hard)]
        for neg in selected:
            rows.append(
                {
                    "anchor": processed_map[src],
                    "positive": processed_map[tgt],
                    "negative": processed_map[neg],
                    "raw_anchor": src,
                    "raw_positive": tgt,
                    "raw_negative": neg,
                    "cluster_id": cluster_id,
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def build_datasets_from_pairs(
    raw_train_pairs: Iterable[tuple[object, object]],
    raw_test_pairs: Iterable[tuple[object, object]],
    dataset_cfg: DatasetConfig,
    preprocessor: TextPreprocessor,
    seed: int,
) -> DatasetBundle:
    """Build leakage-free train triplets, val/test pairs, and corpus from raw pairs."""
    clean_test_pairs = deduplicate_undirected_pairs(raw_test_pairs, preprocessor)
    test_questions = sorted({q for pair in clean_test_pairs for q in pair})
    test_question_set = set(test_questions)

    clean_train_all = [
        (src, tgt)
        for src, tgt in deduplicate_undirected_pairs(raw_train_pairs, preprocessor)
        if src not in test_question_set and tgt not in test_question_set
    ]

    train_val_q_to_cluster = assign_clusters(clean_train_all, start_cluster_id=0)
    max_train_cluster = max(train_val_q_to_cluster.values(), default=-1)
    test_q_to_cluster = assign_clusters(clean_test_pairs, start_cluster_id=max_train_cluster + 1)

    train_cluster_ids, val_cluster_ids = split_clusters(
        list(train_val_q_to_cluster.values()),
        val_ratio=dataset_cfg.val_ratio,
        seed=seed,
    )

    train_pairs = [
        (src, tgt)
        for src, tgt in clean_train_all
        if train_val_q_to_cluster[src] in train_cluster_ids
    ]
    val_pairs_raw = [
        (src, tgt) for src, tgt in clean_train_all if train_val_q_to_cluster[src] in val_cluster_ids
    ]

    train_questions = sorted({q for pair in train_pairs for q in pair})
    val_questions = sorted({q for pair in val_pairs_raw for q in pair})

    all_questions = train_questions + val_questions + test_questions
    processed_list = preprocessor.process_batch(all_questions)
    processed_map = dict(zip(all_questions, processed_list, strict=True))
    tokenized_map = {q: processed_map[q].lower().split() for q in all_questions}

    all_q_to_cluster = {**train_val_q_to_cluster, **test_q_to_cluster}

    train_triplets = _build_train_triplets(
        train_pairs=train_pairs,
        train_questions=train_questions,
        question_to_cluster=all_q_to_cluster,
        processed_map=processed_map,
        tokenized_map=tokenized_map,
        dataset_cfg=dataset_cfg,
        seed=seed,
    )
    val_pairs_df = _build_eval_pairs(
        pos_pairs=val_pairs_raw,
        split_questions=val_questions,
        question_to_cluster=all_q_to_cluster,
        processed_map=processed_map,
        tokenized_map=tokenized_map,
        dataset_cfg=dataset_cfg,
        seed=seed + 1,
    )
    test_pairs_df = _build_eval_pairs(
        pos_pairs=clean_test_pairs,
        split_questions=test_questions,
        question_to_cluster=all_q_to_cluster,
        processed_map=processed_map,
        tokenized_map=tokenized_map,
        dataset_cfg=dataset_cfg,
        seed=seed + 2,
    )

    corpus_rows: list[dict[str, object]] = []
    idx = 0
    for split_name, split_qs in (
        ("train", train_questions),
        ("val", val_questions),
        ("test", test_questions),
    ):
        for q in split_qs:
            corpus_rows.append(
                {
                    "question_id": idx,
                    "raw_text": q,
                    "processed_text": processed_map[q],
                    "cluster_id": all_q_to_cluster[q],
                    "split": split_name,
                }
            )
            idx += 1

    corpus_df = pd.DataFrame(corpus_rows)
    return DatasetBundle(
        train_triplets=train_triplets,
        val_pairs=val_pairs_df,
        test_pairs=test_pairs_df,
        corpus=corpus_df,
    )


def run_dataset_builder(config_path: str | Path) -> DatasetBundle:
    """Load ViQP from Hugging Face cache/hub, build datasets, and save Parquet files."""
    from datasets import load_dataset

    cfg = load_config(config_path)
    preprocessor = TextPreprocessor.from_config(cfg.preprocessing)
    ds = load_dataset(cfg.dataset.name)

    train_split = ds["train"]
    test_split = ds["test"]
    src_col, tgt_col = infer_pair_columns(
        list(train_split.column_names),
        preferred_source=cfg.dataset.source_column,
        preferred_target=cfg.dataset.target_column,
    )

    raw_train = zip(train_split[src_col], train_split[tgt_col], strict=True)
    raw_test = zip(test_split[src_col], test_split[tgt_col], strict=True)

    bundle = build_datasets_from_pairs(
        raw_train_pairs=raw_train,
        raw_test_pairs=raw_test,
        dataset_cfg=cfg.dataset,
        preprocessor=preprocessor,
        seed=cfg.seed,
    )
    bundle.save(cfg.dataset.processed_dir)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build leakage-free train/val/test datasets with BM25 hard negatives."
    )
    parser.add_argument(
        "--config",
        default="configs/train_config.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    bundle = run_dataset_builder(args.config)
    print(
        "Dataset build complete: "
        f"train_triplets={len(bundle.train_triplets):,}, "
        f"val_pairs={len(bundle.val_pairs):,}, "
        f"test_pairs={len(bundle.test_pairs):,}, "
        f"corpus={len(bundle.corpus):,}"
    )


if __name__ == "__main__":
    main()
