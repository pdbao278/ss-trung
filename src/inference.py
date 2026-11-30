from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.config import load_config
from src.evaluate import EncoderProtocol
from src.indexer import FaissIndex
from src.preprocessing import TextPreprocessor


class RerankerProtocol(Protocol):
    """Optional Stage-2 reranker hook (e.g., Cross-Encoder) for v2 extension."""

    def rerank(self, query: str, candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]: ...


class PairVerifierProtocol(Protocol):
    threshold: float

    def predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray: ...


@dataclass(frozen=True)
class PairCheckResult:
    """Result of pairwise duplicate verification."""

    question_1: str
    question_2: str
    similarity_score: float
    is_duplicate: bool
    threshold: float


@dataclass(frozen=True)
class SearchCandidate:
    """Single duplicate-search candidate returned by DuplicateDetector."""

    id: int
    raw_text: str
    score: float
    is_duplicate: bool
    metadata: dict[str, Any]


class DuplicateDetector:
    """End-to-end duplicate question detector combining preprocessing, SBERT, and FAISS."""

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        encoder: EncoderProtocol,
        index: FaissIndex,
        threshold: float,
        reranker: RerankerProtocol | None = None,
        verifier: PairVerifierProtocol | None = None,
    ) -> None:
        if reranker is not None and verifier is not None:
            raise ValueError("Choose either a reranker or a pair verifier.")
        if verifier is not None:
            threshold = verifier.threshold
        if not math.isfinite(float(threshold)):
            raise ValueError(f"threshold must be a finite number, got {threshold}")
        self.preprocessor = preprocessor
        self.encoder = encoder
        self.index = index
        self.threshold = float(threshold)
        self.reranker = reranker
        self.verifier = verifier

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        load_index: bool = True,
        reranker: RerankerProtocol | None = None,
        *,
        load_verifier: bool = True,
    ) -> DuplicateDetector:
        """Instantiate DuplicateDetector from project YAML config, artifacts, and FAISS index."""
        import torch
        from sentence_transformers import SentenceTransformer

        cfg = load_config(config_path)
        preprocessor = TextPreprocessor.from_config(cfg.preprocessing)

        best_dir = Path(cfg.model.best_model_dir)
        verifier_path = os.getenv("VIQP_PAIR_VERIFIER") if load_verifier else None
        if verifier_path and not Path(verifier_path).is_file():
            raise FileNotFoundError(f"Pair verifier not found: {verifier_path}")
        if verifier_path and not (best_dir / "model.safetensors").is_file():
            raise FileNotFoundError(f"Pair verifier requires the local checkpoint: {best_dir}")
        model_path = str(best_dir) if best_dir.exists() else cfg.model.backbone_name
        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = SentenceTransformer(model_path, device=device)
        encoder.max_seq_length = cfg.model.max_seq_length

        verifier = None
        if verifier_path:
            from src.pair_verifier import PairVerifier

            verifier = PairVerifier.load(Path(verifier_path), encoder, best_dir, preprocessor)

        threshold = 0.5
        threshold_file = Path(cfg.evaluation.threshold_path)
        if threshold_file.is_file():
            data = json.loads(threshold_file.read_text(encoding="utf-8"))
            threshold = float(data.get("threshold", 0.5))

        index_dir = Path(cfg.indexing.index_dir)
        if load_index and (index_dir / "index.faiss").is_file():
            index = FaissIndex.load(index_dir)
        else:
            dim = int(encoder.get_sentence_embedding_dimension() or 768)
            index = FaissIndex(dim=dim)

        return cls(
            preprocessor=preprocessor,
            encoder=encoder,
            index=index,
            threshold=threshold,
            reranker=reranker,
            verifier=verifier,
        )

    def check_pair(
        self,
        question_1: str,
        question_2: str,
        threshold: float | None = None,
    ) -> PairCheckResult:
        """Check whether two raw Vietnamese questions have duplicate intent."""
        clean_1 = self.preprocessor.clean(question_1)
        clean_2 = self.preprocessor.clean(question_2)
        proc_1 = self.preprocessor.process(question_1)
        proc_2 = self.preprocessor.process(question_2)

        if not proc_1 or not proc_2:
            raise ValueError("Both questions must contain non-empty text.")

        active_threshold = self.threshold if threshold is None else float(threshold)
        if not math.isfinite(active_threshold):
            raise ValueError(f"threshold must be a finite number, got {active_threshold}")
        if self.verifier is not None:
            score = float(self.verifier.predict([(proc_1, proc_2)])[0])
        else:
            embs = np.asarray(
                self.encoder.encode(
                    [proc_1, proc_2],
                    batch_size=2,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            embs = embs / np.where(norms == 0.0, 1.0, norms)
            score = float(np.dot(embs[0], embs[1]))
        return PairCheckResult(
            question_1=clean_1,
            question_2=clean_2,
            similarity_score=score,
            is_duplicate=score >= active_threshold,
            threshold=active_threshold,
        )

    def search_duplicates(
        self,
        query: str,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> list[SearchCandidate]:
        """Search the FAISS index for Top-K candidate duplicates of a query question."""
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")

        proc_query = self.preprocessor.process(query)
        if not proc_query:
            raise ValueError("Query must contain non-empty text.")

        if self.index.ntotal == 0:
            return []

        query_vec = np.asarray(
            self.encoder.encode(
                [proc_query],
                batch_size=1,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )[0]

        candidate_count = max(top_k, 20) if self.verifier is not None else top_k
        raw_candidates = self.index.search(query_vec, top_k=candidate_count)
        if self.verifier is not None and raw_candidates:
            pairs = [
                (proc_query, self.preprocessor.process(str(candidate.get("raw_text", ""))))
                for candidate in raw_candidates
            ]
            scores = self.verifier.predict(pairs)
            raw_candidates = [
                {**candidate, "score": float(score)}
                for candidate, score in zip(raw_candidates, scores, strict=True)
            ]
            raw_candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
            raw_candidates = raw_candidates[:top_k]
        elif self.reranker is not None and raw_candidates:
            raw_candidates = self.reranker.rerank(query, raw_candidates)

        active_threshold = self.threshold if threshold is None else float(threshold)
        if not math.isfinite(active_threshold):
            raise ValueError(f"threshold must be a finite number, got {active_threshold}")
        results: list[SearchCandidate] = []
        for cand in raw_candidates:
            score = float(cand["score"])
            reserved = {"id", "raw_text", "score"}
            extra_meta = {k: v for k, v in cand.items() if k not in reserved}
            results.append(
                SearchCandidate(
                    id=int(cand["id"]),
                    raw_text=str(cand.get("raw_text", "")),
                    score=score,
                    is_duplicate=score >= active_threshold,
                    metadata=extra_meta,
                )
            )
        return results

    def add_question(
        self,
        question: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Preprocess, encode, and append a new question to the live FAISS index."""
        raw_text = self.preprocessor.clean(question)
        proc_text = self.preprocessor.process(question)
        if not proc_text:
            raise ValueError("Question must not be empty.")

        emb = np.asarray(
            self.encoder.encode(
                [proc_text],
                batch_size=1,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        reserved = {"id", "score", "raw_text", "processed_text"}
        safe_meta = {k: v for k, v in (metadata or {}).items() if k not in reserved}
        item: dict[str, Any] = {
            **safe_meta,
            "raw_text": raw_text,
            "processed_text": proc_text,
        }
        assigned_ids = self.index.add(emb, [item])
        return {"id": assigned_ids[0], **item}
