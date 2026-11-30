# Hệ thống Phát hiện Câu hỏi Trùng lặp Tiếng Việt (PhoBERT Cross-Encoder)

Hệ thống phát hiện cặp câu trùng lặp tiếng Việt sử dụng **PhoBERT Cross-Encoder** (`vinai/phobert-base-v2`), tinh chỉnh qua các giai đoạn trên dữ liệu **ViePAWS**, **ViANLI (negation)** và bộ câu sửa lỗi suy luận logic, cung cấp REST API bằng **FastAPI** và giao diện thử nghiệm **Streamlit** hỗ trợ chuyển đổi trực tiếp giữa các phiên bản mô hình (`lan0`, `lan1_v2`, `lan2_v2`).

---

## 1. Cấu trúc dự án

- `src/` — Mã nguồn tiền xử lý (`preprocessing.py`), cấu hình (`config.py`), kiến trúc Cross-Encoder (`cross_encoder.py`), huấn luyện (`train_cross_encoder.py`, `train_cross_encoder_v2.py`), đánh giá (`eval_cross_encoder.py`, `eval_hard_pairs.py`) và suy luận (`inference.py`).
- `configs/` — Tệp cấu hình YAML cho từng phiên bản:
  - `cross_encoder_config.yaml` (`lan0` — Baseline)
  - `cross_encoder_v2_config.yaml` (`lan1_v2` — ViePAWS)
  - `cross_encoder_lan2_config.yaml` (`lan2_v2` — ViePAWS + ViANLI + cặp sửa lỗi)
- `data/` — Dữ liệu huấn luyện/đánh giá (`lan1/`, `lan2/`) và bộ kiểm thử bẫy suy luận logic (`hard_pairs.json`).
- `api/` — Dịch vụ FastAPI (`main.py`, `schemas.py`) hỗ trợ nạp và phục vụ nhiều phiên bản mô hình.
- `app/` — Giao diện Web Streamlit (`demo.py`) và HTTP client (`client.py`).
- `reports/` — Báo cáo đánh giá, biểu đồ và log huấn luyện theo từng phiên bản (`lan0/`, `lan0_v2/`, `lan1/`, `lan1_v2/`, `lan2_v2/`).
- `run_web.py` — Script khởi chạy đồng thời cả FastAPI backend và Streamlit UI.
- `tests/` — Bộ unit test và integration test.

---

## 2. Cài đặt môi trường

Yêu cầu: Python `3.11+` (khuyến nghị GPU NVIDIA có CUDA).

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

## 3. Huấn luyện & Đánh giá

Tất cả lệnh chạy từ thư mục gốc dự án bằng `.venv`:

```powershell
# Huấn luyện Lần 1 (v2 — ViePAWS)
.\.venv\Scripts\python.exe -m src.train_cross_encoder_v2 --config configs/cross_encoder_v2_config.yaml

# Huấn luyện Lần 2 (v2 — ViePAWS + ViANLI + cặp sửa lỗi)
.\.venv\Scripts\python.exe -m src.train_cross_encoder_v2 --config configs/cross_encoder_lan2_config.yaml

# Đánh giá và so sánh các phiên bản trên bộ câu bẫy suy luận (data/hard_pairs.json)
.\.venv\Scripts\python.exe -m src.eval_hard_pairs `
  --configs configs/cross_encoder_v2_config.yaml configs/cross_encoder_lan2_config.yaml `
  --output-json reports/lan2_v2/hard_pairs_eval.json
```

---

## 4. Khởi chạy FastAPI & Streamlit Demo

### Cách 1: Chạy bằng một lệnh duy nhất

```powershell
.\.venv\Scripts\python.exe run_web.py
```

### Cách 2: Chạy riêng 2 cửa sổ terminal

```powershell
# Terminal 1: FastAPI REST service
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Demo UI
.\.venv\Scripts\python.exe -m streamlit run app/demo.py --server.port 8501
```

### Các endpoint chính
- `GET /health` — Kiểm tra trạng thái service, mô hình mặc định, ngưỡng quyết định và danh sách mô hình khả dụng.
- `GET /models` — Liệt kê các phiên bản mô hình đã nạp (`lan0`, `lan1_v2`, `lan2_v2`).
- `POST /api/v1/check-pair` — So sánh 2 câu (`question_1`, `question_2`, tùy chọn `threshold` và `model_id`).

---

## 5. Kết quả thực nghiệm nổi bật

- **Trên tập Test chuẩn (ngưỡng hiệu chỉnh trên `dev`):**
  - **`lan1_v2`** (`1.096` mẫu `ViePAWS`, $\tau^* = 0.4269$): `Accuracy = 93.89%`, `F1 = 94.01%`, `ROC-AUC = 0.9813`, `PR-AUC = 0.9808`.
  - **`lan2_v2`** (`1.175` mẫu `ViePAWS` + `ViANLI_negation`, $\tau^* = 0.3790$): `Accuracy = 93.96%`, `F1 = 93.69%`, `ROC-AUC = 0.9847`, `PR-AUC = 0.9820` (ở ngưỡng `0.5000`: `Accuracy = 94.13%`, `F1 = 93.83%`).
- **Trên bộ kiểm thử bẫy suy luận logic (`data/hard_pairs.json`, `224` cặp):**
  - **`lan1_v2`** ($\tau^* = 0.4269$): `164/224` (**`73.21%`**).
  - **`lan2_v2`** ($\tau^* = 0.3790$): `196/224` (**`87.50%`**), tăng mạnh ở các nhóm `negation` (`66.18%` → `91.18%`), `time` (`67.39%` → `86.96%`), `quantity` (`78.12%` → `90.62%`) và `condition` (`83.33%` → `93.33%`).

Chi tiết báo cáo từng phiên bản xem trong thư mục [reports/](reports/).

---

## 6. Kiểm thử & Chất lượng mã nguồn

```powershell
# Kiểm tra lint & format
.\.venv\Scripts\python.exe -m ruff check src api app tests
.\.venv\Scripts\python.exe -m ruff format --check src api app tests

# Chạy bộ test
.\.venv\Scripts\python.exe -m pytest tests/ -v -m "not slow"
```
