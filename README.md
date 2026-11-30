# Hệ thống Phát hiện Câu hỏi Trùng lặp Tiếng Việt (Sentence-BERT + `SCM-LAB/ViQP`)

Hệ thống end-to-end phát hiện câu hỏi trùng lặp tiếng Việt sử dụng **Sentence-BERT** (`bkai-foundation-models/vietnamese-bi-encoder`) tinh chỉnh trên bộ dữ liệu **`SCM-LAB/ViQP`**, tối ưu cho GPU **RTX 4050 (6 GB VRAM)**, tìm kiếm vector tốc độ cao bằng **FAISS** (`IndexFlatIP`), cung cấp REST API qua **FastAPI** và giao diện thử nghiệm **Streamlit**.

---

## 1. Kiến trúc tổng thể

1. **Tiền xử lý nhất quán (`src/preprocessing.py`):** Một lớp `TextPreprocessor` duy nhất (chuẩn hóa Unicode `NFC`, lọc ký tự vô hình, tách từ có điều kiện bằng `pyvi`/`underthesea`) dùng chung cho EDA, tạo dữ liệu, huấn luyện, đánh chỉ mục và suy luận API.
2. **Xây dựng dữ liệu chống rò rỉ (`src/dataset_builder.py`):** Gom cụm các cặp paraphrase bằng Connected Components (`networkx`), chia `train_sub` / `val` theo cụm và loại bỏ tuyệt đối câu giao cắt với `test`; sinh bộ ba `(anchor, positive, bm25_hard_negative)` cho huấn luyện và tập đánh giá cân bằng (50% Random + 50% BM25 Hard Negatives).
3. **Huấn luyện & Đánh giá (`src/train_sbert.py`, `src/evaluate.py`):** Tinh chỉnh với `CachedMultipleNegativesRankingLoss` (`batch_size=64`, `mini_batch_size=16`, `bf16=True`, `max_seq_length=128`); chọn ngưỡng quyết định $\tau^*$ duy nhất trên `val` và khóa cứng khi đánh giá trên `test`.
4. **Chỉ mục & Suy luận (`src/indexer.py`, `src/inference.py`):** Đánh chỉ mục toàn bộ `13,391` câu hỏi `ViQP` vào `faiss.IndexFlatIP` trên vector chuẩn hóa L2; `DuplicateDetector` hỗ trợ sẵn `RerankerProtocol` cho Stage-2 Cross-Encoder ở phiên bản tiếp theo.
5. **REST API & Demo UI (`api/`, `app/`):** FastAPI phục vụ 4 endpoint (`/health`, `/api/v1/check-pair`, `/api/v1/search-duplicates`, `/api/v1/index/add`) và Streamlit demo 3 tab.

---

## 2. Cài đặt môi trường

Yêu cầu: Python `3.12+`, Windows/Linux, khuyến nghị GPU NVIDIA có CUDA.

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài PyTorch CUDA (ví dụ CUDA 12.8)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Cài các thư viện còn lại
pip install -r requirements.txt
```

Kiểm tra nhanh GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 3. Chạy Pipeline Huấn luyện & Đánh giá

Tất cả lệnh chạy từ thư mục gốc dự án sau khi kích hoạt `.venv`:

```powershell
# 1. EDA & kiểm tra schema thực tế của SCM-LAB/ViQP
python -m src.eda --output-dir reports/eda

# 2. Tạo tập train_triplets / val_pairs / test_pairs / corpus (0% leakage)
python -m src.dataset_builder --config configs/train_config.yaml

# 3. Đánh giá Zero-shot Baseline
python -m src.evaluate --config configs/train_config.yaml --mode zero-shot

# 4. Fine-tune Sentence-BERT (lưu model tốt nhất tại artifacts/model/best)
python -m src.train_sbert --config configs/train_config.yaml

# 5. Đánh giá chính thức sau fine-tune (chọn ngưỡng τ* trên val, đo trên test)
python -m src.evaluate --config configs/train_config.yaml --mode trained

# 6. Đánh chỉ mục FAISS toàn bộ corpus (artifacts/faiss_index/)
python -m src.indexer --config configs/train_config.yaml
```

---

## 4. Khởi chạy FastAPI & Streamlit Demo

Mở **2 cửa sổ terminal** (đã kích hoạt `.venv`):

```powershell
# Terminal 1: Khởi chạy FastAPI REST service
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Khởi chạy Streamlit Demo UI
streamlit run app/demo.py --server.port 8501
```

### Các endpoint chính
- `GET /health` — Kiểm tra trạng thái service, model đang dùng, ngưỡng $\tau^*$ và số câu hỏi trong FAISS index.
- `POST /api/v1/check-pair` — So sánh 2 câu hỏi (`question_1`, `question_2`, tùy chọn `threshold`).
- `POST /api/v1/search-duplicates` — Tìm Top-K câu hỏi trùng lặp trong FAISS (`query`, `top_k`, tùy chọn `threshold`).
- `POST /api/v1/index/add` — Tiền xử lý, encode và thêm câu hỏi mới trực tiếp vào FAISS index đang chạy.

Với các cặp khó về phủ định, thời hạn hoặc điều kiện, có thể bật bộ xác minh PhoBERT theo [SPEC.md](SPEC.md#10-xác-minh-các-cặp-khó). [Báo cáo thử nghiệm](reports/pair_verifier.md) có kết quả theo từng nhóm.

---

## 5. Kết quả thực nghiệm nổi bật

- **Dataset (`SCM-LAB/ViQP`):** `34,506` cặp train (`9,626` câu hỏi duy nhất), `21,562` cặp test (`3,765` câu hỏi duy nhất), **0** câu hỏi trùng lặp giữa `train_sub` / `val` / `test`.
- **Chỉ số đánh giá trên `test` (ngưỡng $\tau^*$ chọn trên `val`):**
  - **Zero-shot** (`bkai-foundation-models/vietnamese-bi-encoder`, $\tau^* = 0.5467$): `F1 = 0.9694`, `PR-AUC = 0.9961`, `MRR@10 = 0.9971`, `Recall@5 = 0.9981`.
  - **Fine-tuned** (`artifacts/model/best`, $\tau^* = 0.5775$): `F1 = 0.9748`, `PR-AUC = 0.9976`, `MRR@10 = 0.9984`, `Recall@5 = 0.9987`.
- **Độ trễ suy luận trên GPU (`NVIDIA GeForce RTX 4050 Laptop GPU`, `13,391` câu hỏi trong FAISS):**
  - `DuplicateDetector.search_duplicates(..., top_k=10)` (50 truy vấn sau warmup): `mean = 17.07 ms`, `p50 = 15.49 ms`, `p95 = 22.70 ms` (`< 50 ms`).

Chi tiết xem tại [reports/evaluation_report.md](reports/evaluation_report.md) và [reports/eda/viqp_eda_report.md](reports/eda/viqp_eda_report.md).

---

## 6. Kiểm thử & Chất lượng mã nguồn

```powershell
# Kiểm tra lint & format
ruff check src api app tests
ruff format --check src api app tests

# Chạy toàn bộ unit + integration tests kèm độ phủ
pytest tests/ -v -m "not slow" --cov=src --cov=api --cov=app --cov-report=term-missing
```
