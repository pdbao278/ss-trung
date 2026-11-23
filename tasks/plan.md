# Implementation Plan: Hệ thống Phát hiện Câu hỏi Trùng lặp Tiếng Việt (SBERT + `SCM-LAB/ViQP`)

> **Spec nguồn:** [SPEC.md](../SPEC.md)
> **Chiến lược thực thi:** Incremental Implementation + TDD (RED → GREEN → REFACTOR → Commit)

---

## 1. Overview

Triển khai hoàn chỉnh hệ thống phát hiện câu hỏi trùng lặp tiếng Việt sử dụng **Sentence-BERT** (`bkai-foundation-models/vietnamese-bi-encoder`) tinh chỉnh trên bộ dữ liệu **`SCM-LAB/ViQP`**, tối ưu bộ nhớ cho GPU cục bộ **RTX 4050 (6 GB VRAM)**, đánh chỉ mục bằng **FAISS**, phục vụ qua **FastAPI** và minh họa bằng **Streamlit**.

---

## 2. Architecture Decisions

1. **Train-Serve Consistency:** Một lớp `TextPreprocessor` duy nhất trong `src/preprocessing.py` xử lý chuẩn hóa Unicode `NFC` + tách từ có điều kiện (`pyvi`/`underthesea`), dùng chung cho EDA, dataset builder, training, indexing và API.
2. **Leakage-free Dataset Construction:** Sử dụng đồ thị vô hướng (`networkx`) để gom các cặp paraphrase thành Connected Components trước khi chia `train_sub`/`val`, đồng thời loại trừ mọi câu giao cắt với `test`.
3. **6 GB VRAM-Safe Contrastive Training:** Sử dụng `CachedMultipleNegativesRankingLoss` (`mini_batch_size=16`, `batch_size=64`) kết hợp `bf16=True` và `max_seq_length=128` trên bộ ba `(anchor, positive, bm25_hard_negative)`.
4. **Reranker-Ready Interface:** `DuplicateDetector` trong `src/inference.py` định nghĩa sẵn `RerankerProtocol` tùy chọn (`reranker=None` ở v1) để cắm thêm Cross-Encoder ở v2 không phá vỡ API.
5. **Fast Deterministic Tests:** Mọi unit/integration test mặc định chạy bằng `FakeEncoder` (vector 16-dim chuẩn hóa L2) + dữ liệu tổng hợp nhỏ, không cần tải model hay mạng; smoke test với model/dataset thật gắn `@pytest.mark.slow`.

---

## 3. Dependency Graph

```text
Task 1: Project Scaffold, Git Init, .venv & Config Loader
   │
   ├── Task 2: Vietnamese TextPreprocessor (Unicode NFC + Word Segmentation)
   │      │
   │      ├── Task 3: EDA Script cho SCM-LAB/ViQP (verify real columns & stats)
   │      │
   │      └── Task 4: Leakage-free Dataset Builder & BM25 Hard Negative Mining
   │             │
   │             ├── Task 5: Evaluation Module (Pairwise + Retrieval + Threshold τ*)
   │             │      │
   │             │      └── Task 6: SBERT Fine-tuning Pipeline & Zero-shot vs Trained Runs
   │             │
   │             └── Task 7: FAISS Indexer (L2-norm IndexFlatIP + Metadata Persistence)
   │                    │
   │                    └── Task 8: DuplicateDetector (Inference + RerankerProtocol hook)
   │                           │
   │                           ├── Task 9: FastAPI REST Service (/health, /check-pair, /search-duplicates, /index/add)
   │                           │      │
   │                           │      └── Task 10: Streamlit Demo UI kết nối FastAPI
   │                           │
   │                           └── Task 11: End-to-End Indexing, Benchmark Latency & Final Report
```

> **Cơ hội chạy song song:** Sau Task 2, Task 3 (EDA) và khung logic Task 4 (Dataset Builder) có thể triển khai gần nhau; sau Task 4, Task 5 (Evaluation) và Task 7 (FAISS Indexer) độc lập với nhau trước khi hội tụ ở Task 8 & Task 11.

---

## 4. Detailed Tasks & Checkpoints

### Phase 1: Foundation & Vietnamese Preprocessing

#### Task 1: Project Scaffold, Git Init, Environment & Config Loader
**Description:** Khởi tạo Git repo, `.gitignore`, cấu trúc thư mục, `pyproject.toml`, `requirements.txt`, `configs/train_config.yaml`, thiết lập `.venv` (Python 3.12 + CUDA PyTorch), và xây dựng module tải/validate cấu hình `src/config.py` theo TDD.

**Acceptance criteria:**
- [ ] Git repo khởi tạo thành công; `.gitignore` loại trừ `.venv/`, `data/`, `artifacts/`, `__pycache__/`, `.pytest_cache/`, `.env`.
- [ ] `.venv` cài đủ thư viện trong `requirements.txt`, kiểm tra `torch.cuda.is_available() == True` trên RTX 4050.
- [ ] `load_config("configs/train_config.yaml")` trả về đối tượng config đầy đủ kiểu dữ liệu và báo lỗi `ValueError` khi cấu hình sai (VD: `val_ratio` ngoài `(0, 1)`, `max_seq_length <= 0`).

**Verification:**
- [ ] Tests pass: `pytest tests/test_config.py -v`
- [ ] Lint pass: `ruff check src tests`
- [ ] Manual check: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`

**Dependencies:** None
**Files likely touched:** `.gitignore`, `pyproject.toml`, `requirements.txt`, `configs/train_config.yaml`, `src/__init__.py`, `src/config.py`, `tests/test_config.py`
**Estimated scope:** Medium (5 files code/config)

---

#### Task 2: Vietnamese TextPreprocessor (Unicode NFC + Conditional Word Segmentation)
**Description:** Xây dựng `TextPreprocessor` và `PreprocessConfig` trong `src/preprocessing.py` xử lý chuẩn hóa Unicode NFC, lọc ký tự vô hình/khoảng trắng thừa, hỗ trợ bật/tắt tách từ tiếng Việt (`pyvi` hoặc fallback `underthesea`) và prefix (`query: ` cho E5) dùng chung cho train và serve.

**Acceptance criteria:**
- [ ] Chuẩn hóa cùng một chuỗi tiếng Việt ở dạng NFD và NFC ra kết quả giống hệt nhau.
- [ ] Khi `use_word_segmentation=True`, văn bản được tách từ đúng (`"câu hỏi"` → `"câu_hỏi"`).
- [ ] Khi `use_word_segmentation=False` và `prefix="query: "`, không tách từ và thêm đúng tiền tố.
- [ ] Xử lý an toàn chuỗi rỗng, chuỗi chỉ gồm khoảng trắng hoặc ký tự điều khiển (`\u200b`).

**Verification:**
- [ ] Tests pass: `pytest tests/test_preprocessing.py -v`
- [ ] Lint pass: `ruff check src tests`

**Dependencies:** Task 1
**Files likely touched:** `src/preprocessing.py`, `tests/test_preprocessing.py`
**Estimated scope:** Small (2 files)

---

### Checkpoint 1: Foundation Ready
- [ ] `pytest tests/ -v -m "not slow"` pass 100%
- [ ] `ruff check src tests` sạch lỗi
- [ ] GPU CUDA + bộ tách từ tiếng Việt hoạt động ổn định trong `.venv`
- [ ] Đã commit sạch sẽ lên Git

---

### Phase 2: Data Engineering (`SCM-LAB/ViQP`) & Evaluation Core

#### Task 3: EDA & Schema Inspection cho `SCM-LAB/ViQP`
**Description:** Xây dựng script `src/eda.py` để tải `SCM-LAB/ViQP`, tự động xác nhận tên cột thực tế của tập `train`/`test`, thống kê phân bố số dòng, giá trị null/trùng lặp, độ dài câu hỏi (p50/p95/p99), và tỷ lệ câu hỏi giao cắt giữa `train` và `test`; xuất báo cáo ra `reports/eda/viqp_eda_report.md`.

**Acceptance criteria:**
- [ ] Hàm phân tích `compute_eda_stats(train_pairs, test_pairs)` tính chính xác số lượng cặp, self-duplicates, reverse-duplicates, độ dài token và số câu hỏi overlap giữa `train` và `test`.
- [ ] Chạy thực tế trên `SCM-LAB/ViQP` sinh báo cáo `reports/eda/viqp_eda_report.md` và cập nhật đúng tên cột vào `configs/train_config.yaml` nếu cần.

**Verification:**
- [ ] Tests pass: `pytest tests/test_eda.py -v`
- [ ] Run real EDA: `python -m src.eda --output-dir reports/eda`
- [ ] Manual check: Kiểm tra nội dung `reports/eda/viqp_eda_report.md`

**Dependencies:** Task 2
**Files likely touched:** `src/eda.py`, `tests/test_eda.py`, `configs/train_config.yaml`, `reports/eda/viqp_eda_report.md`
**Estimated scope:** Small (3 files)

---

#### Task 4: Leakage-Free Dataset Builder & BM25 Hard Negative Mining
**Description:** Xây dựng `src/dataset_builder.py` thực hiện: (1) gom cụm Connected Components bằng `networkx`, (2) chia `train_sub`/`val` theo cụm và loại bỏ overlap với `test`, (3) sinh triplets `(anchor, positive, hard_negative)` cho `train` dùng BM25 (khác cụm), và (4) sinh tập `val_pairs` / `test_pairs` cân bằng gồm 50% Random + 50% BM25 Hard Negatives, kèm tập `corpus.parquet` cho retrieval.

**Acceptance criteria:**
- [ ] `0` câu hỏi (sau chuẩn hóa) xuất hiện đồng thời ở hai tập bất kỳ trong `{train_sub, val, test}`.
- [ ] `0` mẫu negative (Random hoặc BM25 Hard Negative) thuộc cùng Connected Component với `anchor`.
- [ ] Tính tất định: chạy lại với cùng `seed` cho ra cùng kết quả chia tập.
- [ ] Chạy thực tế trên `SCM-LAB/ViQP` tạo đủ các file `.parquet` trong `data/processed/`.

**Verification:**
- [ ] Tests pass: `pytest tests/test_dataset_builder.py -v`
- [ ] Run pipeline: `python -m src.dataset_builder --config configs/train_config.yaml`
- [ ] Lint pass: `ruff check src tests`

**Dependencies:** Task 3
**Files likely touched:** `src/dataset_builder.py`, `tests/test_dataset_builder.py`
**Estimated scope:** Medium (2 files)

---

#### Task 5: Evaluation Engine (Pairwise Classification, Threshold Tuning & Retrieval Metrics)
**Description:** Xây dựng `src/evaluate.py` cung cấp: tính cosine similarity theo batch, tìm ngưỡng tối ưu $\tau^*$ tối đa hóa F1 **chỉ trên tập `val`**, đánh giá Pairwise (`F1`, `Precision`, `Recall`, `PR-AUC`, `ROC-AUC`), đánh giá Retrieval (`Recall@1`, `Recall@5`, `Recall@10`, `MRR@10`), trích xuất danh sách lỗi tiêu biểu (False Positive / False Negative), và hỗ trợ chạy CLI cho cả `--mode zero-shot` và `--mode trained`.

**Acceptance criteria:**
- [ ] `find_best_threshold(scores, labels)` tìm đúng ngưỡng tối ưu F1 trên dữ liệu tổng hợp.
- [ ] `compute_retrieval_metrics(query_embs, corpus_embs, ground_truth)` tính chính xác `Recall@K` và `MRR@10`.
- [ ] Xuất kết quả ra JSON (`reports/eval_<mode>.json`) và ngưỡng tối ưu ra `artifacts/threshold.json`.
- [ ] Chạy `--mode zero-shot` trên `bkai-foundation-models/vietnamese-bi-encoder` để có mốc baseline thực tế.

**Verification:**
- [ ] Tests pass: `pytest tests/test_evaluate.py -v`
- [ ] Run baseline: `python -m src.evaluate --config configs/train_config.yaml --mode zero-shot`
- [ ] Lint pass: `ruff check src tests`

**Dependencies:** Task 4
**Files likely touched:** `src/evaluate.py`, `tests/conftest.py`, `tests/test_evaluate.py`
**Estimated scope:** Medium (3 files)

---

### Checkpoint 2: Data & Baseline Verified
- [ ] Báo cáo EDA `reports/eda/viqp_eda_report.md` và dữ liệu `data/processed/*.parquet` hoàn chỉnh, 0% leakage
- [ ] Có điểm số Zero-shot Baseline thực tế trên `val` và `test`
- [ ] Toàn bộ test suite pass (`pytest tests/ -v -m "not slow"`) và đã commit

---

### Phase 3: SBERT Fine-tuning & Vector Search Pipeline

#### Task 6: SBERT Fine-tuning Pipeline (RTX 4050 6 GB Optimized)
**Description:** Xây dựng `src/train_sbert.py` sử dụng `sentence-transformers` v3 (`SentenceTransformerTrainer`) với `CachedMultipleNegativesRankingLoss` (`mini_batch_size=16`, `batch_size=64`), `BatchSamplers.NO_DUPLICATES`, `bf16=True`, `max_seq_length=128`, tích hợp evaluator trên tập `val` để lưu checkpoint tốt nhất (`load_best_model_at_end=True`), sau đó chạy fine-tune và so sánh với baseline zero-shot.

**Acceptance criteria:**
- [ ] Unit test xác minh hàm dựng dataset/args/loss chạy chuẩn không lỗi cấu hình (không yêu cầu chạy train thật trong unit test).
- [ ] Huấn luyện thực tế trên RTX 4050 hoàn thành không gặp OOM (peak VRAM < 6 GB) và lưu model tốt nhất tại `artifacts/model/best/`.
- [ ] Đánh giá `--mode trained` vượt baseline zero-shot về F1 và MRR@10, xuất bảng so sánh vào `reports/evaluation_report.md`.

**Verification:**
- [ ] Tests pass: `pytest tests/test_train_sbert.py -v`
- [ ] Run training & eval: `python -m src.train_sbert --config configs/train_config.yaml` và `python -m src.evaluate --config configs/train_config.yaml --mode trained`

**Dependencies:** Task 5
**Files likely touched:** `src/train_sbert.py`, `tests/test_train_sbert.py`, `reports/evaluation_report.md`
**Estimated scope:** Medium (3 files)

---

#### Task 7: FAISS Vector Indexer (L2-Norm `IndexFlatIP` + Persistence)
**Description:** Xây dựng `src/indexer.py` đóng gói `FaissIndex` quản lý vector đã chuẩn hóa L2, ánh xạ ID ↔ câu hỏi gốc/metadata, hỗ trợ `build`, `add`, `search(vector, top_k)`, `save(dir)`, và `load(dir)`, kèm CLI để đánh chỉ mục toàn bộ kho câu hỏi `ViQP`.

**Acceptance criteria:**
- [ ] Tìm kiếm trên vector đã chuẩn hóa L2 trả về đúng cosine similarity theo thứ tự giảm dần.
- [ ] `save()` rồi `load()` khôi phục chính xác 100% số vector, metadata và kết quả truy vấn.
- [ ] Xử lý an toàn trường hợp biên: index rỗng trả về `[]`, `top_k > ntotal` tự giới hạn bằng `ntotal`, thêm câu hỏi mới cập nhật đúng kích thước index.

**Verification:**
- [ ] Tests pass: `pytest tests/test_indexer.py -v`
- [ ] Lint pass: `ruff check src tests`

**Dependencies:** Task 2
**Files likely touched:** `src/indexer.py`, `tests/test_indexer.py`
**Estimated scope:** Small (2 files)

---

#### Task 8: Inference Engine (`DuplicateDetector` + `RerankerProtocol` Hook)
**Description:** Xây dựng `src/inference.py` kết nối `TextPreprocessor`, Encoder (SentenceTransformer hoặc `FakeEncoder`), `FaissIndex`, ngưỡng $\tau^*$, và `RerankerProtocol` tùy chọn (`None` ở v1). Cung cấp 3 phương thức chính: `check_pair(q1, q2)`, `search_duplicates(query, top_k, threshold)`, và `add_question(question, metadata)`.

**Acceptance criteria:**
- [ ] `check_pair` áp dụng đúng `TextPreprocessor` và trả về `similarity_score`, `is_duplicate`, `threshold`.
- [ ] `search_duplicates` trả về danh sách ứng viên Top-K gắn cờ `is_duplicate` theo ngưỡng $\tau^*$; nếu truyền `reranker` tùy chọn thì áp dụng tái xếp hạng đúng thứ tự.
- [ ] `add_question` từ chối chuỗi rỗng (`ValueError`), tiền xử lý và cập nhật trực tiếp vào `FaissIndex` để truy vấn sau tìm thấy ngay.

**Verification:**
- [ ] Tests pass: `pytest tests/test_inference.py -v`
- [ ] Lint pass: `ruff check src tests`

**Dependencies:** Task 5, Task 7
**Files likely touched:** `src/inference.py`, `tests/test_inference.py`
**Estimated scope:** Small (2 files)

---

### Checkpoint 3: Model & Search Engine Complete
- [ ] Model fine-tuned lưu tại `artifacts/model/best/` + `artifacts/threshold.json`
- [ ] FAISS index xây dựng xong từ kho câu hỏi `ViQP` tại `artifacts/faiss_index/`
- [ ] Toàn bộ test suite pass và độ phủ code lõi đạt mục tiêu

---

### Phase 4: REST API, Streamlit Demo UI & Final Verification

#### Task 9: FastAPI REST Service
**Description:** Xây dựng `api/schemas.py` và `api/main.py` với 4 endpoint: `GET /health`, `POST /api/v1/check-pair`, `POST /api/v1/search-duplicates`, `POST /api/v1/index/add`, hỗ trợ dependency injection để test bằng `FakeEncoder` qua `TestClient` và đo thời gian suy luận (`latency_ms`).

**Acceptance criteria:**
- [ ] `GET /health` trả về trạng thái `ok`, tên model, ngưỡng mặc định, và số lượng câu hỏi trong index.
- [ ] `POST /api/v1/check-pair` và `POST /api/v1/search-duplicates` trả về đúng schema, mã `200`, kèm `latency_ms`; trả `422` khi đầu vào rỗng hoặc `top_k <= 0`.
- [ ] `POST /api/v1/index/add` thêm thành công câu hỏi mới và truy vấn lại qua `/search-duplicates` tìm thấy câu hỏi đó.

**Verification:**
- [ ] Tests pass: `pytest tests/test_api.py -v`
- [ ] Lint pass: `ruff check src api tests`

**Dependencies:** Task 8
**Files likely touched:** `api/__init__.py`, `api/schemas.py`, `api/main.py`, `tests/test_api.py`
**Estimated scope:** Medium (4 files)

---

#### Task 10: Streamlit Demo UI
**Description:** Xây dựng giao diện thử nghiệm `app/demo.py` kết nối tới FastAPI backend với 3 tab chức năng: (1) So sánh 2 câu hỏi (`check-pair`), (2) Tìm câu hỏi trùng lặp trong kho (`search-duplicates` có thanh trượt điều chỉnh ngưỡng $\tau$ & `top_k`), (3) Thêm câu hỏi mới vào kho (`index/add`), kèm hiển thị điểm cosine similarity và độ trễ.

**Acceptance criteria:**
- [ ] Khởi chạy sạch sẽ không lỗi import/cú pháp, xử lý thân thiện khi API backend chưa bật (hiển thị thông báo lỗi rõ ràng thay vì crash traceback).
- [ ] Tách hàm gọi HTTP client (`app/client.py`) có unit test kiểm tra payload và xử lý lỗi mạng.

**Verification:**
- [ ] Tests pass: `pytest tests/test_demo_client.py -v`
- [ ] Lint pass: `ruff check src api app tests`

**Dependencies:** Task 9
**Files likely touched:** `app/__init__.py`, `app/client.py`, `app/demo.py`, `tests/test_demo_client.py`
**Estimated scope:** Medium (4 files)

---

#### Task 11: End-to-End Indexing, Latency Benchmark & Final QA
**Description:** Chạy đánh chỉ mục toàn bộ kho câu hỏi `ViQP` bằng model fine-tuned, đo độ trễ thực tế của `/api/v1/search-duplicates` (mục tiêu `< 50 ms` trên GPU), chạy full test suite + coverage report + lint, và hoàn thiện `README.md` hướng dẫn chạy dự án.

**Acceptance criteria:**
- [ ] `pytest tests/ -v -m "not slow" --cov=src --cov=api` pass 100% với coverage $\ge$ 85%.
- [ ] `ruff check src api app tests` và `ruff format --check` báo `0` lỗi.
- [ ] Độ trễ p95 của `search-duplicates` đạt `< 50 ms` trên GPU (ghi nhận trong `reports/evaluation_report.md`).
- [ ] `README.md` đầy đủ hướng dẫn cài đặt, chạy train/eval, chạy API và Streamlit.

**Verification:**
- [ ] Run index: `python -m src.indexer --config configs/train_config.yaml`
- [ ] Run full QA: `pytest tests/ -v -m "not slow" --cov=src --cov=api` & `ruff check src api app tests`

**Dependencies:** Task 6, Task 9, Task 10
**Files likely touched:** `README.md`, `reports/evaluation_report.md`
**Estimated scope:** Small (2 files)

---

### Checkpoint 4: Project Complete
- [ ] Tất cả tiêu chí thành công trong `SPEC.md` (Section 8) đều đạt
- [ ] Không còn thay đổi chưa commit (`git status` sạch)
- [ ] Sẵn sàng bàn giao & demo

---

## 5. Risks and Mitigations

| Risk | Impact | Mitigation |
| :--- | :---: | :--- |
| **`pyvi` lỗi build wheel trên Windows + Python 3.12** | High | Kiểm tra ngay ở Task 1; nếu lỗi, tự động fallback sang `underthesea` (hoặc cài bản wheel tương thích) thông qua lớp trừu tượng `tokenizer_fn` trong `TextPreprocessor`. |
| **OOM trên GPU RTX 4050 (6 GB VRAM)** | High | Dùng `bf16=True`, `max_seq_length=128`, `CachedMultipleNegativesRankingLoss(mini_batch_size=16)`, tự động `torch.cuda.empty_cache()` giữa train và eval. |
| **Tên cột thực tế của `SCM-LAB/ViQP` khác giả định** | Med | Task 3 (EDA) chạy sớm nhất để đọc và xác nhận schema thật trước khi chạy `dataset_builder`. |
| **Overlap lớn giữa `train` và `test` gốc của `ViQP`** | Med | Kiểm tra định lượng trong EDA (Task 3) và khử overlap tuyệt đối ở bước xây dựng tập (Task 4), ghi rõ số lượng dòng đã lọc vào báo cáo. |
| **False Negatives trong BM25 Hard Negative Mining** | Med | Loại bỏ mọi ứng viên cùng Connected Component và bỏ qua Top-1/Top-2 quá sát nếu cần; kiểm chứng trực tiếp bằng mẫu lỗi trong báo cáo đánh giá. |
