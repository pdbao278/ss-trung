from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from src.preprocessing import TextPreprocessor, remove_vietnamese_diacritics

_PUNCT_SPACE_RE = re.compile(r"[\W_]+", re.UNICODE)

_OPPOSITION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bchưa\b", re.IGNORECASE), "đã"),
    (re.compile(r"\bđã\b", re.IGNORECASE), "chưa"),
    (re.compile(r"\bkhông\b", re.IGNORECASE), "có"),
    (re.compile(r"\btrước\b", re.IGNORECASE), "sau"),
    (re.compile(r"\bsau\b", re.IGNORECASE), "trước"),
    (re.compile(r"\btối đa\b", re.IGNORECASE), "tối thiểu"),
    (re.compile(r"\btối thiểu\b", re.IGNORECASE), "tối đa"),
    (re.compile(r"\bnhiều nhất\b", re.IGNORECASE), "ít nhất"),
    (re.compile(r"\bít nhất\b", re.IGNORECASE), "nhiều nhất"),
    (re.compile(r"\btrên\b", re.IGNORECASE), "dưới"),
    (re.compile(r"\bdưới\b", re.IGNORECASE), "trên"),
    (re.compile(r"\bmở cửa\b", re.IGNORECASE), "đóng cửa"),
    (re.compile(r"\bđóng cửa\b", re.IGNORECASE), "mở cửa"),
    (re.compile(r"\bcấm\b", re.IGNORECASE), "cho phép"),
)

_STANDARD_LOGIC_EXAMPLES: tuple[tuple[str, str, str, int], ...] = (
    (
        "condition",
        "Chưa đóng học phí thì đăng ký môn được không?",
        "Chưa đóng học phí thì có được đăng ký môn học không?",
        1,
    ),
    (
        "negation",
        "Chưa đóng học phí thì đăng ký môn được không?",
        "Đã đóng học phí thì có được đăng ký môn học không?",
        0,
    ),
    (
        "paraphrase",
        "Đổi mật khẩu ở đâu vậy?",
        "Muốn đổi mật khẩu thì vào đâu vậy?",
        1,
    ),
    (
        "scope",
        "Máy tính HP còn bảo hành không?",
        "Máy tính HP còn được đổi trả không?",
        0,
    ),
    (
        "time",
        "Thư viện mở cửa mấy giờ?",
        "Thư viện đóng cửa lúc mấy giờ vậy?",
        0,
    ),
)


@dataclass(frozen=True)
class PairExample:
    """Normalized sentence-pair sample for cross-encoder training and evaluation."""

    id: str
    sentence1: str
    sentence2: str
    label: int
    raw_sentence1: str
    raw_sentence2: str
    category: str = ""
    is_unseen: bool = True
    cluster_id: str = ""


@dataclass(frozen=True)
class VilexNormFilterStats:
    """Transparency stats for ViLexNorm identical-pair filtering."""

    original_count: int
    filtered_count: int
    dropped_count: int


def _build_pair_example(
    sample_id: str,
    raw_1: str,
    raw_2: str,
    label: int,
    preprocessor: TextPreprocessor,
    category: str = "",
    train_clean_sentences: set[str] | None = None,
    cluster_id: str = "",
) -> PairExample:
    if label not in (0, 1):
        raise ValueError(f"Pair label must be 0 or 1, got {label!r} for id={sample_id!r}")

    clean_1 = preprocessor.clean(raw_1)
    clean_2 = preprocessor.clean(raw_2)
    proc_1 = preprocessor.process(raw_1)
    proc_2 = preprocessor.process(raw_2)
    if not clean_1 or not clean_2 or not proc_1 or not proc_2:
        raise ValueError(f"Pair contains empty text after preprocessing: id={sample_id!r}")

    is_unseen = True
    if train_clean_sentences is not None:
        is_unseen = clean_1 not in train_clean_sentences and clean_2 not in train_clean_sentences

    return PairExample(
        id=sample_id,
        sentence1=proc_1,
        sentence2=proc_2,
        label=int(label),
        raw_sentence1=clean_1,
        raw_sentence2=clean_2,
        category=category,
        is_unseen=is_unseen,
        cluster_id=cluster_id,
    )


def load_viepaws_split(
    path: str | Path,
    preprocessor: TextPreprocessor,
    train_clean_sentences: set[str] | None = None,
) -> list[PairExample]:
    """Load and preprocess one ViePAWS JSON split (train/dev/test)."""
    split_path = Path(path)
    if not split_path.is_file():
        raise FileNotFoundError(f"ViePAWS split file not found: {split_path}")

    records = json.loads(split_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected JSON list in {split_path}, got {type(records).__name__}")

    items: list[PairExample] = []
    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Expected object at index {idx} in {split_path}")
        sample_id = str(row.get("id", f"{split_path.stem}_{idx}"))
        raw_1 = str(row.get("sentence1", ""))
        raw_2 = str(row.get("sentence2", ""))
        raw_label = row.get("label")
        if isinstance(raw_label, bool) or not isinstance(raw_label, int):
            raise ValueError(f"Invalid label {raw_label!r} at index {idx} in {split_path}")
        items.append(
            _build_pair_example(
                sample_id=sample_id,
                raw_1=raw_1,
                raw_2=raw_2,
                label=raw_label,
                preprocessor=preprocessor,
                category=str(row.get("type", "")),
                train_clean_sentences=train_clean_sentences,
            )
        )
    return items


def load_viepaws_datasets(
    viepaws_dir: str | Path,
    preprocessor: TextPreprocessor,
) -> dict[str, list[PairExample]]:
    """Load ViePAWS train, dev, and test splits and mark test unseen pairs."""
    base = Path(viepaws_dir)
    train_items = load_viepaws_split(base / "train.json", preprocessor)
    train_clean = {s for item in train_items for s in (item.raw_sentence1, item.raw_sentence2)}
    dev_items = load_viepaws_split(
        base / "dev.json", preprocessor, train_clean_sentences=train_clean
    )
    test_items = load_viepaws_split(
        base / "test.json", preprocessor, train_clean_sentences=train_clean
    )
    return {"train": train_items, "dev": dev_items, "test": test_items}


def augment_bidirectional(pairs: Sequence[PairExample]) -> list[PairExample]:
    """Duplicate each pair in reverse order (s2, s1) when the two texts differ."""
    augmented: list[PairExample] = []
    for item in pairs:
        augmented.append(item)
        if item.sentence1 != item.sentence2:
            augmented.append(
                PairExample(
                    id=f"{item.id}__rev",
                    sentence1=item.sentence2,
                    sentence2=item.sentence1,
                    label=item.label,
                    raw_sentence1=item.raw_sentence2,
                    raw_sentence2=item.raw_sentence1,
                    category=item.category,
                    is_unseen=item.is_unseen,
                    cluster_id=item.cluster_id,
                )
            )
    return augmented


def sample_viqp_stage1_pairs(
    processed_dir: str | Path,
    preprocessor: TextPreprocessor,
    max_pairs: int,
    seed: int,
    forbidden_clean_sentences: Iterable[str] = (),
) -> list[PairExample]:
    """Sample balanced clean question pairs from ViQP train_triplets for Stage 1."""
    if max_pairs <= 0:
        return []

    triplets_path = Path(processed_dir) / "train_triplets.parquet"
    if not triplets_path.is_file():
        raise FileNotFoundError(f"ViQP train triplets not found: {triplets_path}")

    df = pd.read_parquet(triplets_path)
    anchor_col = "raw_anchor" if "raw_anchor" in df.columns else "anchor"
    pos_col = "raw_positive" if "raw_positive" in df.columns else "positive"
    neg_col = "raw_negative" if "raw_negative" in df.columns else "negative"

    forbidden = {preprocessor.clean(s) for s in forbidden_clean_sentences if preprocessor.clean(s)}

    pos_pool: list[tuple[str, str]] = []
    neg_pool: list[tuple[str, str]] = []
    for row in df.itertuples(index=False):
        a = preprocessor.clean(str(getattr(row, anchor_col)))
        p = preprocessor.clean(str(getattr(row, pos_col)))
        n = preprocessor.clean(str(getattr(row, neg_col)))
        if not a or not p or a in forbidden or p in forbidden or a == p:
            continue
        pos_pool.append((a, p))
        if n and n not in forbidden and a != n:
            neg_pool.append((a, n))

    if not pos_pool or not neg_pool:
        return []

    rng = np.random.default_rng(seed)
    half = max_pairs // 2
    n_pos = min(half + (max_pairs % 2), len(pos_pool))
    n_neg = min(max_pairs - n_pos, len(neg_pool))

    pos_indices = rng.choice(len(pos_pool), size=n_pos, replace=False)
    neg_indices = rng.choice(len(neg_pool), size=n_neg, replace=False)

    sampled: list[PairExample] = []
    for offset, idx in enumerate(pos_indices):
        raw_1, raw_2 = pos_pool[int(idx)]
        sampled.append(
            _build_pair_example(
                sample_id=f"viqp_pos_{offset}",
                raw_1=raw_1,
                raw_2=raw_2,
                label=1,
                preprocessor=preprocessor,
                category="viqp_question",
            )
        )
    for offset, idx in enumerate(neg_indices):
        raw_1, raw_2 = neg_pool[int(idx)]
        sampled.append(
            _build_pair_example(
                sample_id=f"viqp_neg_{offset}",
                raw_1=raw_1,
                raw_2=raw_2,
                label=0,
                preprocessor=preprocessor,
                category="viqp_question",
            )
        )
    return sampled


def load_standard_hard_pairs(
    path: str | Path,
    preprocessor: TextPreprocessor,
) -> dict[str, list[PairExample]]:
    """Load grouped standard-Vietnamese hard pairs from data/hard_pairs.json."""
    hard_path = Path(path)
    if not hard_path.is_file():
        raise FileNotFoundError(f"Hard pairs file not found: {hard_path}")

    raw = json.loads(hard_path.read_text(encoding="utf-8"))
    splits: dict[str, list[PairExample]] = {}
    for split_name in ("train", "validation", "test", "examples"):
        if split_name not in raw:
            continue
        items: list[PairExample] = []
        for idx, (category, anchor, same, different) in enumerate(raw[split_name]):
            items.append(
                _build_pair_example(
                    sample_id=f"hard_{split_name}_{idx}_pos",
                    raw_1=str(anchor),
                    raw_2=str(same),
                    label=1,
                    preprocessor=preprocessor,
                    category=str(category),
                )
            )
            items.append(
                _build_pair_example(
                    sample_id=f"hard_{split_name}_{idx}_neg",
                    raw_1=str(anchor),
                    raw_2=str(different),
                    label=0,
                    preprocessor=preprocessor,
                    category=str(category),
                )
            )
        splits[split_name] = items
    return splits


def load_standard_logic_examples(preprocessor: TextPreprocessor) -> list[PairExample]:
    """Return standard-Vietnamese equivalents of the architecture logic-trap table."""
    return [
        _build_pair_example(
            sample_id=f"std_logic_{idx}",
            raw_1=s1,
            raw_2=s2,
            label=label,
            preprocessor=preprocessor,
            category=category,
        )
        for idx, (category, s1, s2, label) in enumerate(_STANDARD_LOGIC_EXAMPLES)
    ]


def _normalize_alpha_num(text: str) -> str:
    return _PUNCT_SPACE_RE.sub("", text.lower())


def filter_vilexnorm_pairs(
    raw_pairs: Sequence[tuple[str, str]],
    preprocessor: TextPreprocessor,
    *,
    prefix: str = "vilex",
) -> tuple[list[PairExample], VilexNormFilterStats]:
    """Filter out ViLexNorm pairs identical or differing only in punctuation/whitespace."""
    kept: list[PairExample] = []
    for idx, (orig, norm) in enumerate(raw_pairs):
        c1 = preprocessor.clean(orig)
        c2 = preprocessor.clean(norm)
        if not c1 or not c2:
            continue
        if c1.lower() == c2.lower() or _normalize_alpha_num(c1) == _normalize_alpha_num(c2):
            continue
        kept.append(
            _build_pair_example(
                sample_id=f"{prefix}_{idx}",
                raw_1=c1,
                raw_2=c2,
                label=1,
                preprocessor=preprocessor,
                category="vilexnorm",
            )
        )
    total = len(raw_pairs)
    stats = VilexNormFilterStats(
        original_count=total,
        filtered_count=len(kept),
        dropped_count=total - len(kept),
    )
    return kept, stats


def load_vilexnorm_split(
    csv_path: str | Path,
    preprocessor: TextPreprocessor,
) -> tuple[list[PairExample], VilexNormFilterStats]:
    """Load and filter one ViLexNorm CSV split (original, normalized)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"ViLexNorm split file not found: {path}")
    df = pd.read_csv(path)
    if not {"original", "normalized"}.issubset(df.columns):
        raise ValueError(f"ViLexNorm CSV {path} missing 'original'/'normalized' columns.")
    raw_pairs = [
        (
            "" if pd.isna(r.original) else str(r.original),
            "" if pd.isna(r.normalized) else str(r.normalized),
        )
        for r in df.itertuples(index=False)
    ]
    return filter_vilexnorm_pairs(raw_pairs, preprocessor, prefix=f"vilex_{path.stem}")


def load_chat_pairs_jsonl(
    jsonl_path: str | Path,
    preprocessor: TextPreprocessor,
) -> list[PairExample]:
    """Load labeled chat/teencode evaluation pairs from JSON Lines."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Chat pairs JSONL not found: {path}")
    required = {"id", "cluster_id", "sentence1", "sentence2", "label", "category"}
    items: list[PairExample] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict) or not required.issubset(row.keys()):
            raise ValueError(f"Invalid chat_pairs schema at {path}:{line_no}")
        raw_label = row["label"]
        if isinstance(raw_label, bool) or not isinstance(raw_label, int):
            raise ValueError(f"Invalid label {raw_label!r} at {path}:{line_no}")
        items.append(
            _build_pair_example(
                sample_id=str(row["id"]),
                raw_1=str(row["sentence1"]),
                raw_2=str(row["sentence2"]),
                label=raw_label,
                preprocessor=preprocessor,
                category=str(row["category"]),
                cluster_id=str(row["cluster_id"]),
            )
        )
    return items


def validate_chat_pairs_no_leakage(
    dev_items: Sequence[PairExample],
    test_items: Sequence[PairExample],
    train_clean_sentences: Iterable[str] = (),
) -> None:
    """Verify zero cluster overlap between dev/test and zero sentence overlap with train."""
    dev_clusters = {item.cluster_id for item in dev_items if item.cluster_id}
    test_clusters = {item.cluster_id for item in test_items if item.cluster_id}
    overlap_clusters = dev_clusters & test_clusters
    if overlap_clusters:
        raise ValueError(f"Cluster leakage between dev and test: {sorted(overlap_clusters)}")

    dev_sents = {s.lower() for item in dev_items for s in (item.raw_sentence1, item.raw_sentence2)}
    test_sents = {
        s.lower() for item in test_items for s in (item.raw_sentence1, item.raw_sentence2)
    }
    if dev_sents & test_sents:
        raise ValueError("Sentence leakage detected between chat dev and test.")

    train_norm = {s.strip().lower() for s in train_clean_sentences if s.strip()}
    if (dev_sents | test_sents) & train_norm:
        raise ValueError("Sentence leakage detected between chat dev/test and training sentences.")


def _apply_opposition_transform(text: str) -> str | None:
    for pattern, replacement in _OPPOSITION_RULES:
        if pattern.search(text):
            transformed = pattern.sub(replacement, text, count=1)
            if transformed != text:
                return transformed
    return None


def generate_vilexnorm_hard_negatives(
    pos_pairs: Sequence[PairExample],
    preprocessor: TextPreprocessor,
    *,
    seed: int,
    max_negatives: int | None = None,
) -> list[PairExample]:
    """Generate label-0 chat negatives (BM25 hard negs, oppositions, and both-chat pairs)."""
    if len(pos_pairs) < 2:
        return []

    target = max_negatives if max_negatives is not None else len(pos_pairs)
    if target <= 0:
        return []

    rng = np.random.default_rng(seed)
    negatives: list[PairExample] = []

    # 1. Intentional logic opposition on normalized side while keeping chat original side
    opp_candidates: list[tuple[str, str]] = []
    for item in pos_pairs:
        flipped = _apply_opposition_transform(item.raw_sentence2)
        if flipped is not None and preprocessor.clean(flipped) != item.raw_sentence1:
            opp_candidates.append((item.raw_sentence1, flipped))

    rng.shuffle(opp_candidates)  # type: ignore[arg-type]
    opp_quota = min(len(opp_candidates), max(1, target // 3))
    for idx, (chat_s, opp_s) in enumerate(opp_candidates[:opp_quota]):
        negatives.append(
            _build_pair_example(
                sample_id=f"chat_opp_{idx}",
                raw_1=chat_s,
                raw_2=opp_s,
                label=0,
                preprocessor=preprocessor,
                category="chat_opposition",
            )
        )

    # 2. BM25 hard negatives across distinct ViLexNorm entries
    norm_corpus = [item.raw_sentence2 for item in pos_pairs]
    tokenized_norm = [s.lower().split() for s in norm_corpus]
    bm25 = BM25Okapi(tokenized_norm)

    bm25_indices = np.arange(len(pos_pairs))
    rng.shuffle(bm25_indices)
    bm25_quota = max(0, target - len(negatives))
    both_chat_budget = max(1, bm25_quota // 3)
    both_chat_added = 0

    for idx_pos in bm25_indices:
        if len(negatives) >= target:
            break
        i = int(idx_pos)
        anchor_orig = pos_pairs[i].raw_sentence1
        anchor_norm = pos_pairs[i].raw_sentence2
        scores = np.asarray(bm25.get_scores(anchor_norm.lower().split()), dtype=np.float64)
        scores[i] = -np.inf
        best_j = int(np.argmax(scores))
        cand_norm = pos_pairs[best_j].raw_sentence2
        cand_orig = pos_pairs[best_j].raw_sentence1
        if cand_norm.lower() == anchor_norm.lower() or cand_orig.lower() == anchor_orig.lower():
            continue

        # Mix both-chat negatives and chat-vs-normalized negatives
        if both_chat_added < both_chat_budget:
            other = remove_vietnamese_diacritics(cand_orig) if both_chat_added % 2 else cand_orig
            if other.lower() != anchor_orig.lower():
                negatives.append(
                    _build_pair_example(
                        sample_id=f"chat_both_neg_{len(negatives)}",
                        raw_1=anchor_orig,
                        raw_2=other,
                        label=0,
                        preprocessor=preprocessor,
                        category="chat_both_neg",
                    )
                )
                both_chat_added += 1
                continue

        negatives.append(
            _build_pair_example(
                sample_id=f"chat_bm25_neg_{len(negatives)}",
                raw_1=anchor_orig,
                raw_2=cand_norm,
                label=0,
                preprocessor=preprocessor,
                category="chat_bm25_neg",
            )
        )

    return negatives[:target]


def augment_drop_diacritics(
    pairs: Sequence[PairExample],
    preprocessor: TextPreprocessor,
    *,
    drop_rate: float = 0.15,
    seed: int = 42,
) -> list[PairExample]:
    """Augment a deterministic fraction of BOTH label 0 and label 1 by stripping accents."""
    if not pairs or drop_rate <= 0.0:
        return list(pairs)

    rng = np.random.default_rng(seed)
    augmented: list[PairExample] = list(pairs)

    for label in (0, 1):
        label_indices = [idx for idx, p in enumerate(pairs) if p.label == label]
        if not label_indices:
            continue
        n_pick = max(1, int(round(len(label_indices) * drop_rate)))
        n_pick = min(n_pick, len(label_indices))
        picked = rng.choice(label_indices, size=n_pick, replace=False)
        for pick_idx in picked:
            item = pairs[int(pick_idx)]
            drop_first = bool(rng.integers(0, 2))
            s1 = (
                remove_vietnamese_diacritics(item.raw_sentence1)
                if drop_first
                else item.raw_sentence1
            )
            s2 = (
                item.raw_sentence2
                if drop_first
                else remove_vietnamese_diacritics(item.raw_sentence2)
            )
            c1 = preprocessor.clean(s1)
            c2 = preprocessor.clean(s2)
            if not c1 or not c2 or (c1 == item.raw_sentence1 and c2 == item.raw_sentence2):
                continue
            augmented.append(
                _build_pair_example(
                    sample_id=f"{item.id}__nodiac",
                    raw_1=c1,
                    raw_2=c2,
                    label=item.label,
                    preprocessor=preprocessor,
                    category=f"{item.category}_nodiac" if item.category else "nodiac",
                    cluster_id=item.cluster_id,
                )
            )
    return augmented


def build_stage2_training_pairs(
    viepaws_train: Sequence[PairExample],
    vilexnorm_train_pos: Sequence[PairExample],
    preprocessor: TextPreprocessor,
    *,
    chat_ratio: float = 0.25,
    drop_diacritics_rate: float = 0.15,
    bidirectional: bool = True,
    seed: int = 42,
) -> tuple[list[PairExample], dict[str, Any]]:
    """Mix standard ViePAWS with balanced ViLexNorm positives + chat negatives (20-30%)."""
    if not viepaws_train:
        raise ValueError("viepaws_train must not be empty.")
    if not vilexnorm_train_pos:
        raise ValueError("vilexnorm_train_pos must not be empty.")

    rng = np.random.default_rng(seed)
    target_chat_total = max(2, int(round(len(viepaws_train) * (chat_ratio / (1.0 - chat_ratio)))))
    target_pos = target_chat_total // 2
    target_neg = target_chat_total - target_pos

    pos_indices = rng.choice(
        len(vilexnorm_train_pos),
        size=min(target_pos, len(vilexnorm_train_pos)),
        replace=False,
    )
    sampled_pos = [vilexnorm_train_pos[int(i)] for i in pos_indices]

    # Also synthesize some both-chat positive pairs (chat vs no-accent chat)
    both_chat_pos: list[PairExample] = []
    for idx, item in enumerate(sampled_pos[: max(1, len(sampled_pos) // 4)]):
        no_acc = remove_vietnamese_diacritics(item.raw_sentence1)
        if no_acc and no_acc.lower() != item.raw_sentence1.lower():
            both_chat_pos.append(
                _build_pair_example(
                    sample_id=f"chat_both_pos_{idx}",
                    raw_1=item.raw_sentence1,
                    raw_2=no_acc,
                    label=1,
                    preprocessor=preprocessor,
                    category="chat_both_pos",
                )
            )

    chat_pos_all = [*sampled_pos, *both_chat_pos][:target_pos]
    chat_neg_all = generate_vilexnorm_hard_negatives(
        sampled_pos, preprocessor, seed=seed, max_negatives=target_neg
    )

    chat_pool = [*chat_pos_all, *chat_neg_all]
    combined = [*viepaws_train, *chat_pool]
    combined = augment_drop_diacritics(
        combined, preprocessor, drop_rate=drop_diacritics_rate, seed=seed
    )
    if bidirectional:
        combined = augment_bidirectional(combined)

    actual_chat = len(chat_pool)
    actual_total = len(viepaws_train) + actual_chat
    stats = {
        "standard_count": len(viepaws_train),
        "chat_positives": len(chat_pos_all),
        "chat_negatives": len(chat_neg_all),
        "actual_chat_ratio": actual_chat / actual_total if actual_total else 0.0,
        "final_train_size": len(combined),
    }
    return combined, stats
