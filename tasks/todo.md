# Task Checklist (`SCM-LAB/ViQP` + Sentence-BERT)

> Chi tiết acceptance criteria và lệnh kiểm chứng xem tại [plan.md](plan.md).

## Phase 1: Foundation & Vietnamese Preprocessing
- [x] **Task 1:** Project Scaffold, Git Init, `.venv` & Config Loader (`src/config.py`)
- [x] **Task 2:** Vietnamese `TextPreprocessor` (`src/preprocessing.py`)
- [x] **Checkpoint 1:** Foundation Ready (`pytest`, `ruff`, GPU CUDA + tokenizer OK)

## Phase 2: Data Engineering & Evaluation Core
- [x] **Task 3:** EDA & Schema Inspection cho `SCM-LAB/ViQP` (`src/eda.py`)
- [x] **Task 4:** Leakage-Free Dataset Builder & BM25 Hard Negative Mining (`src/dataset_builder.py`)
- [x] **Task 5:** Evaluation Engine + Zero-shot Baseline (`src/evaluate.py`)
- [x] **Checkpoint 2:** Data & Baseline Verified (0% leakage + có mốc Zero-shot)

## Phase 3: SBERT Fine-tuning & Vector Search Pipeline
- [x] **Task 6:** SBERT Fine-tuning Pipeline trên RTX 4050 6 GB (`src/train_sbert.py`)
- [x] **Task 7:** FAISS Vector Indexer (`src/indexer.py`)
- [x] **Task 8:** Inference Engine `DuplicateDetector` + `RerankerProtocol` (`src/inference.py`)
- [x] **Checkpoint 3:** Model & Search Engine Complete

## Phase 4: REST API, Streamlit Demo UI & Final QA
- [x] **Task 9:** FastAPI REST Service (`api/schemas.py`, `api/main.py`) — `tests/test_api.py` pass 9/9 (`api/` coverage 100%)
- [x] **Task 10:** Streamlit Demo UI (`app/client.py`, `app/demo.py`) — `tests/test_demo_client.py` pass 4/4
- [x] **Task 11:** End-to-End Indexing, Latency Benchmark & Final QA (`README.md`) — FAISS `13,391` vectors, GPU p95 `22.70 ms`, full suite pass `137/137` (`src` + `api` coverage `91%`), `ruff check` & `ruff format --check` pass `0` lỗi
- [x] **Checkpoint 4:** Project Complete (Coverage $\ge$ 85% ✓, latency `< 50 ms` GPU ✓, clean Git ✓)
