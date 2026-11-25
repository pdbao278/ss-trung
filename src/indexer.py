from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd

from src.config import load_config
from src.evaluate import EncoderProtocol


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class FaissIndex:
    """FAISS IndexFlatIP wrapper storing L2-normalized embeddings and question metadata."""

    def __init__(
        self,
        dim: int,
        index: faiss.Index | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        self.dim = int(dim)
        self.index: faiss.Index = index if index is not None else faiss.IndexFlatIP(self.dim)
        self.metadata: list[dict[str, Any]] = list(metadata) if metadata is not None else []

    @property
    def ntotal(self) -> int:
        """Return total number of indexed vectors."""
        return int(self.index.ntotal)

    def add(self, embeddings: np.ndarray, items: Sequence[dict[str, Any]]) -> list[int]:
        """Normalize and add vectors alongside matching metadata records."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"embeddings must be a 2D array, got shape {arr.shape}")
        if arr.shape[1] != self.dim:
            raise ValueError(
                f"Embedding dimension ({arr.shape[1]}) does not match index dim ({self.dim})"
            )
        if arr.shape[0] != len(items):
            raise ValueError(
                f"embeddings rows ({arr.shape[0]}) and items ({len(items)}) must be equal."
            )
        if arr.shape[0] == 0:
            return []

        normed = _l2_normalize(arr)
        start_id = self.ntotal
        self.index.add(normed)
        self.metadata.extend(dict(item) for item in items)
        return list(range(start_id, self.ntotal))

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        """Search Top-K nearest vectors by cosine similarity (inner product on L2-norm)."""
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        if self.ntotal == 0:
            return []

        vec = np.asarray(query_embedding, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        if vec.ndim != 2 or vec.shape[1] != self.dim:
            raise ValueError(
                f"query_embedding must have dimension {self.dim}, got shape {vec.shape}"
            )

        normed = _l2_normalize(vec)
        k = min(int(top_k), self.ntotal)
        scores, indices = self.index.search(normed, k)

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist(), strict=True):
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append({**self.metadata[idx], "id": int(idx), "score": float(score)})
        return results

    def save(self, index_dir: str | Path) -> None:
        """Persist FAISS index, metadata, and dimension config to disk."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "index.faiss"))
        (out_dir / "metadata.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False),
            encoding="utf-8",
        )
        (out_dir / "config.json").write_text(
            json.dumps({"dim": self.dim}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_dir: str | Path) -> FaissIndex:
        """Load a previously saved FaissIndex from disk."""
        in_dir = Path(index_dir)
        index_file = in_dir / "index.faiss"
        meta_file = in_dir / "metadata.json"
        if not index_file.is_file() or not meta_file.is_file():
            raise FileNotFoundError(f"FAISS index files not found in: {in_dir}")

        index = faiss.read_index(str(index_file))
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        return cls(dim=int(index.d), index=index, metadata=metadata)


def build_index_from_corpus(
    corpus_df: pd.DataFrame,
    encoder: EncoderProtocol,
    batch_size: int = 64,
) -> FaissIndex:
    """Encode corpus questions and construct a FaissIndex."""
    if corpus_df.empty:
        raise ValueError("Cannot build FAISS index from empty corpus dataframe.")

    texts = corpus_df["processed_text"].tolist()
    embeddings = np.asarray(
        encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )

    items = corpus_df.to_dict(orient="records")
    index = FaissIndex(dim=int(embeddings.shape[1]))
    index.add(embeddings, items)
    return index


def run_indexer(config_path: str | Path, use_backbone_fallback: bool = False) -> Path:
    """Load corpus and trained SBERT model, build FAISS index, and save to disk."""
    import torch
    from sentence_transformers import SentenceTransformer

    cfg = load_config(config_path)
    corpus_df = pd.read_parquet(Path(cfg.dataset.processed_dir) / "corpus.parquet")

    best_dir = Path(cfg.model.best_model_dir)
    if best_dir.exists():
        model_path = str(best_dir)
    elif use_backbone_fallback:
        model_path = cfg.model.backbone_name
    else:
        raise FileNotFoundError(
            f"Trained model directory not found: {best_dir}. Run training first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_path, device=device)
    model.max_seq_length = cfg.model.max_seq_length

    index = build_index_from_corpus(corpus_df, encoder=model, batch_size=cfg.evaluation.batch_size)
    out_dir = Path(cfg.indexing.index_dir)
    index.save(out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index from processed ViQP corpus.")
    parser.add_argument(
        "--config",
        default="configs/train_config.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    out_dir = run_indexer(args.config)
    print(f"FAISS index saved to: {out_dir}")


if __name__ == "__main__":
    main()
