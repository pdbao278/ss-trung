# Task Checklist (`SCM-LAB/ViQP` + Sentence-BERT)

> Chi tiết acceptance criteria và lệnh kiểm chứng xem tại [plan.md](plan.md).

## Phase 1: Foundation & Vietnamese Preprocessing
- [x] **Task 1:** Project Scaffold, Git Init, `.venv` & Config Loader (`src/config.py`)
- [x] **Task 2:** Vietnamese `TextPreprocessor` (`src/preprocessing.py`)
- [x] **Checkpoint 1:** Foundation Ready (`pytest`, `ruff`, GPU CUDA + tokenizer OK)

## Phase 2: Data Engineering & Evaluation Core
- [x] **Task 3:** EDA & Schema Inspection cho `SCM-LAB/ViQP` (`src/eda.py`)
- [ ] **Task 4:** Leakage-Free Dataset Builder & BM25 Hard Negative Mining (`src/dataset_builder.py`)
- [ ] **Task 5:** Evaluation Engine + Zero-shot Baseline (`src/evaluate.py`)
- [ ] **Checkpoint 2:** Data & Baseline Verified (0% leakage + có mốc Zero-shot)

## Phase 3: SBERT Fine-tuning & Vector Search Pipeline
- [ ] **Task 6:** SBERT Fine-tuning Pipeline trên RTX 4050 6 GB (`src/train_sbert.py`)
- [ ] **Task 7:** FAISS Vector Indexer (`src/indexer.py`)
- [ ] **Task 8:** Inference Engine `DuplicateDetector` + `RerankerProtocol` (`src/inference.py`)
- [ ] **Checkpoint 3:** Model & Search Engine Complete

## Phase 4: REST API, Streamlit Demo UI & Final QA
- [ ] **Task 9:** FastAPI REST Service (`api/schemas.py`, `api/main.py`)
- [ ] **Task 10:** Streamlit Demo UI (`app/client.py`, `app/demo.py`)
- [ ] **Task 11:** End-to-End Indexing, Latency Benchmark & Final QA (`README.md`)
- [ ] **Checkpoint 4:** Project Complete (Coverage $\ge$ 85%, latency `< 50 ms` GPU, clean Git)
