from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.config import load_config, load_cross_encoder_config
from src.evaluate import EncoderProtocol
from src.indexer import FaissIndex
from src.preprocessing import TextPreprocessor


class RerankerProtocol(Protocol):
    """Optional Stage-2 reranker hook (e.g., Cross-Encoder) for v2 extension."""

    def rerank(self, query: str, candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]: ...


class PairVerifierProtocol(Protocol):
    threshold: float

    def predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray: ...


class CrossEncoderProtocol(Protocol):
    """Protocol shared by PhoBERTCrossEncoder and test FakeCrossEncoder."""

    threshold: float
    model_name: str

    def predict(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> np.ndarray: ...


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
        cross_encoder: CrossEncoderProtocol | None = None,
        candidate_k: int = 30,
    ) -> None:
        active_stage2 = sum(
            component is not None for component in (reranker, verifier, cross_encoder)
        )
        if active_stage2 > 1:
            raise ValueError("Choose at most one of reranker, verifier, or cross_encoder.")
        if candidate_k <= 0:
            raise ValueError(f"candidate_k must be > 0, got {candidate_k}")
        if verifier is not None:
            threshold = verifier.threshold
        elif cross_encoder is not None:
            threshold = cross_encoder.threshold
        if not math.isfinite(float(threshold)):
            raise ValueError(f"threshold must be a finite number, got {threshold}")
        self.preprocessor = preprocessor
        self.encoder = encoder
        self.index = index
        self.threshold = float(threshold)
        self.reranker = reranker
        self.verifier = verifier
        self.cross_encoder = cross_encoder
        self.candidate_k = int(candidate_k)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        load_index: bool = True,
        reranker: RerankerProtocol | None = None,
        *,
        load_verifier: bool = True,
        load_cross_encoder: bool = True,
    ) -> DuplicateDetector:
        """Instantiate DuplicateDetector from project YAML config, artifacts, and FAISS index."""
        import torch
        from sentence_transformers import SentenceTransformer

        cfg = load_config(config_path)
        preprocessor = TextPreprocessor.from_config(cfg.preprocessing)

        best_dir = Path(cfg.model.best_model_dir)
        verifier_path = os.getenv("VIQP_PAIR_VERIFIER") if load_verifier else None
        cross_encoder_path = os.getenv("VIQP_CROSS_ENCODER") if load_cross_encoder else None
        if verifier_path and cross_encoder_path:
            raise ValueError("Cannot enable both VIQP_PAIR_VERIFIER and VIQP_CROSS_ENCODER.")
        if verifier_path and not Path(verifier_path).is_file():
            raise FileNotFoundError(f"Pair verifier not found: {verifier_path}")
        if verifier_path and not (best_dir / "model.safetensors").is_file():
            raise FileNotFoundError(f"Pair verifier requires the local checkpoint: {best_dir}")
        if cross_encoder_path and not Path(cross_encoder_path).is_dir():
            raise FileNotFoundError(f"Cross-encoder checkpoint not found: {cross_encoder_path}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cross_encoder = None
        candidate_k = 30
        if cross_encoder_path:
            from src.cross_encoder import PhoBERTCrossEncoder

            ce_cfg_path = os.getenv(
                "VIQP_CROSS_ENCODER_CONFIG", "configs/cross_encoder_config.yaml"
            )
            ce_cfg = load_cross_encoder_config(ce_cfg_path)
            ce_preprocessor = TextPreprocessor.from_config(ce_cfg.preprocessing)
            cross_encoder = PhoBERTCrossEncoder.load(
                Path(cross_encoder_path),
                preprocessor=ce_preprocessor,
                expected_max_length=ce_cfg.model.max_length,
                expected_truncation=ce_cfg.model.truncation,
                expected_symmetry_mode=ce_cfg.model.symmetry_mode,
                device=device,
                fp16=ce_cfg.training.stage1.fp16,
            )
            candidate_k = ce_cfg.serving.candidate_k

        model_path = str(best_dir) if best_dir.exists() else cfg.model.backbone_name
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
            cross_encoder=cross_encoder,
            candidate_k=candidate_k,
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
        if not clean_1 or not clean_2:
            raise ValueError("Both questions must contain non-empty text.")

        active_threshold = self.threshold if threshold is None else float(threshold)
        if not math.isfinite(active_threshold):
            raise ValueError(f"threshold must be a finite number, got {active_threshold}")

        if clean_1 == clean_2:
            return PairCheckResult(
                question_1=clean_1,
                question_2=clean_2,
                similarity_score=1.0,
                is_duplicate=1.0 >= active_threshold,
                threshold=active_threshold,
            )

        proc_1 = self.preprocessor.process(question_1)
        proc_2 = self.preprocessor.process(question_2)
        if not proc_1 or not proc_2:
            raise ValueError("Both questions must contain non-empty text.")

        if self.cross_encoder is not None:
            score = float(self.cross_encoder.predict([(clean_1, clean_2)])[0])
        elif self.verifier is not None:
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

        clean_query = self.preprocessor.clean(query)
        proc_query = self.preprocessor.process(query)
        if not clean_query or not proc_query:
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

        if self.cross_encoder is not None:
            candidate_count = max(top_k, self.candidate_k)
        elif self.verifier is not None:
            candidate_count = max(top_k, 20)
        else:
            candidate_count = top_k

        raw_candidates = self.index.search(query_vec, top_k=candidate_count)
        if self.cross_encoder is not None and raw_candidates:
            pairs = [
                (clean_query, str(candidate.get("raw_text", ""))) for candidate in raw_candidates
            ]
            scores = self.cross_encoder.predict(pairs)
            raw_candidates = [
                {**candidate, "score": float(score)}
                for candidate, score in zip(raw_candidates, scores, strict=True)
            ]
            raw_candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
            raw_candidates = raw_candidates[:top_k]
        elif self.verifier is not None and raw_candidates:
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
