# Spec: Hệ thống Phân loại Câu Trùng ý Tiếng Việt (PhoBERT Cross-Encoder 2 Giai đoạn + Nền tảng SBERT/FAISS)

> **Trạng thái:** Đặc tả **v2** (PhoBERT cross-encoder fine-tune 2 giai đoạn cho văn phong chuẩn và ngôn ngữ chat/teencode), kế thừa và giữ tương thích ngược với nền tảng **v1** (SBERT + FAISS + `pair_verifier` đã triển khai trong repo).
> **Tài liệu kiến trúc:** [KIEN_TRUC.md](KIEN_TRUC.md) · **Đề xuất v1:** [DE_XUAT_HE_THONG_SBERT_VIQP.md](DE_XUAT_HE_THONG_SBERT_VIQP.md)
> **Môi trường phát triển:** Windows, Python `3.12.10`, GPU `NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM)`.

---

## 1. Mục tiêu và Phạm vi (Objective & Scope)

Xây dựng hệ thống end-to-end **Phân loại hai câu tiếng Việt có trùng ý hay không** (`1 = Trùng ý`, `0 = Khác ý`) cho phép người dùng nhập câu theo văn phong chuẩn, không dấu, viết tắt hoặc teencode; đồng thời duy trì khả năng **tìm kiếm và thêm câu trong kho** bằng SBERT + FAISS của phiên bản v1.

### Phạm vi chức năng

1. **Giai đoạn 1 — Nền tảng ngữ nghĩa và logic (Văn phong chuẩn):**
   - Fine-tune toàn bộ `vinai/phobert-base-v2` (cross-encoder, đầu phân loại nhị phân) trên **ViePAWS** (`train`/`dev`/`test`), có thể bổ sung một phần câu hỏi chuẩn từ **ViQP** kèm mẫu âm khó sạch để quen cấu trúc câu hỏi.
   - Chốt trước pipeline làm sạch nhẹ và **1 bộ tách từ cố định** dùng chung cho cả 2 giai đoạn (chạy ablation nhanh *có tách từ* vs *không tách từ* trên dev).
   - Augment cả hai chiều `(A, B)` và `(B, A)` khi huấn luyện để học tính đối xứng; chọn checkpoint và ngưỡng trên dev ViePAWS; đo mốc nền trên toàn bộ test ViePAWS (**1.096 cặp**), nhóm **597 cặp chưa xuất hiện trong train**, và các **cặp khó viết chuẩn** (`data/hard_pairs.json` + phiên bản viết chuẩn của các bẫy phủ định, thời gian, số lượng, điều kiện).
2. **Giai đoạn 2 — Mở rộng sang teencode, viết tắt và không dấu:**
   - **Bước 2a (Đo thực trạng):** Đánh giá trực tiếp checkpoint và ngưỡng Giai đoạn 1 trên `dev.csv` **ViLexNorm đã lọc cặp trùng khớp** và tập `data/chat_pairs/dev.jsonl` (cả nhãn `0` và `1`), so sánh với SBERT và `pair_verifier`. Nếu đạt mốc (`Recall >= 90%`, `FPR <= 10%`), chốt luôn checkpoint Giai đoạn 1.
   - **Bước 2b (Fine-tune bổ sung có kiểm soát):** Nếu chưa đạt, fine-tune tiếp từ checkpoint Giai đoạn 1 với *learning rate* nhỏ hơn; trộn ViePAWS train với ViLexNorm train đã lọc **kèm bắt buộc mẫu âm khó nhãn `0` trên phong cách chat** (chống *shortcut learning*) và augment bỏ dấu 10–20% cho **cả nhãn `0` và nhãn `1`**.
   - **Hiệu chỉnh & chống hồi quy:** Áp dụng **Temperature Scaling** trên dev, chọn ngưỡng đa tiêu chí (`FPR <= 10%` trên dev chat rồi tối đa hóa Recall/F1) và kiểm tra không hồi quy trên tập chuẩn Giai đoạn 1.
3. **Phục vụ qua API, Tìm kiếm kho và Demo UI:**
   - Giữ nguyên hợp đồng REST API (`FastAPI`): `GET /health`, `POST /api/v1/check-pair`, `POST /api/v1/search-duplicates`, `POST /api/v1/index/add`.
   - Nạp chế độ PhoBERT cross-encoder v2 qua cấu hình/biến môi trường (kèm kiểm tra fingerprint của checkpoint, tokenizer, bộ tách từ, tham số hiệu chỉnh và ngưỡng); hỗ trợ dùng chính cross-encoder v2 thay `pair_verifier` làm reranker cho `search-duplicates` khi đạt chuẩn.
   - Duy trì giao diện thử nghiệm `Streamlit` (`app/demo.py`) hiển thị rõ kết luận **Trùng ý / Khác ý**, điểm số, ngưỡng và độ trễ.

### Ngoài phạm vi (Out of Scope)

- Dùng từ điển thay thế teencode cứng (rule-based normalization) vì dễ sai ngữ cảnh với viết tắt đa nghĩa (như `hp` = học phí vs hãng máy HP).
- Triển khai Vector DB phân tán (`Qdrant` / `Milvus`) và hạ tầng Docker/Kubernetes production.
- Fine-tune lại mô hình SBERT trên dữ liệu chat để cải thiện tầng recall FAISS (xếp vào pha mở rộng sau khi hoàn tất cross-encoder v2).

---

## 2. Tech Stack và Ràng buộc Tài nguyên

| Thành phần | Công nghệ & Phiên bản mục tiêu | Ghi chú |
| :--- | :--- | :--- |
| **Ngôn ngữ & Môi trường** | Python `3.12.10` + `.venv` cục bộ | Tách biệt hoàn toàn khỏi Python hệ thống |
| **Deep Learning** | `torch>=2.4` (CUDA), `accelerate>=0.34` | Hỗ trợ `fp16`/`bf16` tối ưu cho GPU **6 GB VRAM** |
| **Cross-Encoder (v2)** | `transformers>=4.45`, `datasets>=3.0`, `vinai/phobert-base-v2` | `AutoModelForSequenceClassification` (`num_labels=2`), `max_length=256` |
| **Bi-Encoder & FAISS (v1)** | `sentence-transformers>=3.2`, `bkai-foundation-models/vietnamese-bi-encoder`, `faiss-cpu>=1.8` | Phục vụ `search-duplicates` / `index/add` (`IndexFlatIP`, 768-dim L2-norm, `max_seq_length=128`) |
| **Tách từ Tiếng Việt** | `pyvi` *(fallback `underthesea`; `VnCoreNLP` chỉ dùng nếu chấp thuận phụ thuộc Java)* | Cố định **1 bộ tách từ** cho cả GĐ1 & GĐ2; lưu vào fingerprint |
| **Mining, Calibration & Metrics** | `rank-bm25>=0.2.2`, `networkx>=3.3`, `scikit-learn>=1.5`, `scipy>=1.13`, `numpy>=1.26`, `pandas>=2.2` | BM25 hard negatives, Temperature Scaling, F1/Precision/Recall/FPR |
| **API & Demo UI** | `fastapi>=0.115`, `uvicorn>=0.32`, `pydantic>=2.9`, `streamlit>=1.39` | REST API + giao diện kiểm thử |
| **Config & Quality** | `pyyaml>=6.0`, `pytest>=8.3`, `pytest-cov>=5.0`, `httpx>=0.27`, `ruff>=0.7` | Quản lý cấu hình, kiểm thử và lint |

**Ràng buộc bộ nhớ khi phục vụ song song:** Khi nạp đồng thời SBERT (v1) và PhoBERT cross-encoder (v2), bộ nhớ ở FP32 khoảng **~1,1 GB** (vừa GPU 6 GB VRAM). Ưu tiên bật `fp16` trên GPU; nếu triển khai chỉ dùng CPU, có thể xuất cross-encoder sang `ONNX Runtime` (INT8) ở bước tối ưu hóa.

---

## 3. Đặc tả Dữ liệu và Chống rò rỉ (Data Specification)

### 3.1. ViePAWS (Dữ liệu chính Giai đoạn 1)
- Đường dẫn: `data/ViePAWS/train.json` (**8.860** cặp: 4.412 nhãn 0 / 4.448 nhãn 1), `dev.json` (**1.106** cặp: 565 / 541), `test.json` (**1.096** cặp: 550 / 546) — bản phát hành `f70072c`.
- Quy tắc đánh giá: trong 1.096 cặp test có **499 cặp** trùng ít nhất một vế nguyên văn với train; bắt buộc báo cáo đồng thời trên toàn bộ 1.096 cặp và nhóm **597 cặp hoàn toàn mới (unseen)**.

### 3.2. Dữ liệu câu hỏi & cặp khó chuẩn (Bổ trợ Giai đoạn 1)
- **ViQP (`SCM-LAB/ViQP`):** giữ nguyên pipeline v1 (`data/processed/*.parquet`) cho SBERT/FAISS; có thể trích một phần tập train ViQP (cặp cùng cụm = nhãn `1`, mẫu âm khó đã lọc sạch = nhãn `0`) bổ sung vào Giai đoạn 1 để tăng độ phủ dạng câu hỏi.
- **Cặp khó viết chuẩn (`data/hard_pairs.json` + bản viết chuẩn của bảng ví dụ):** dùng kiểm tra khả năng nhận biết phủ định, mốc thời gian, số lượng và điều kiện trên tiếng Việt chuẩn.

### 3.3. ViLexNorm (Giai đoạn 2)
- Tệp `data/ViLexNorm/ViLexNorm.csv` (10.463 cặp) thiếu cột nhãn và cột chia tập. Giai đoạn 2 sử dụng bộ chia chính thức `train.csv`, `dev.csv`, `test.csv` từ repo tác giả.
- **Quy tắc lọc bắt buộc (chống tăng điểm ảo):** loại bỏ mọi cặp có `clean(original).lower() == clean(normalized).lower()` hoặc chỉ khác dấu câu/khoảng trắng. Mọi báo cáo ViLexNorm phải ghi rõ `số cặp sau lọc / tổng số cặp gốc`.
- **Quy tắc tạo mẫu âm nhãn `0` (chống *shortcut learning*):** tuyệt đối không chỉ đưa cặp nhãn `1` của ViLexNorm vào train. Phải tạo kèm mẫu âm `0` trên cùng phong cách chat gồm:
  1. Hard negatives tìm bằng BM25/SBERT giữa các câu khác nhau trong ViLexNorm train.
  2. Mẫu đối lập có chủ đích (giữ nguyên vế chat, đổi phủ định/thời gian/số lượng/điều kiện ở vế chuẩn hóa).
  3. Cặp có cả hai vế đều là chat/không dấu cho cả nhãn `0` và nhãn `1`.

### 3.4. Tập câu chat có nhãn (`data/chat_pairs/`)
- Định dạng lưu: JSON Lines tại `data/chat_pairs/dev.jsonl` và `data/chat_pairs/test.jsonl`.
- Schema tối thiểu mỗi dòng:
  ```json
  {
    "id": "chat_0001",
    "cluster_id": "hoc_phi_dang_ky_mon",
    "sentence1": "chưa đóng hp thì đk môn đc ko?",
    "sentence2": "Đã đóng học phí thì có được đăng ký môn học không?",
    "label": 0,
    "category": "negation_condition"
  }
  ```
- **Quy mô tối thiểu:** **200–300 cặp cho `dev.jsonl`** và **300–500 cặp cho `test.jsonl`**, cân bằng khoảng **50% nhãn `0` / 50% nhãn `1`** (đảm bảo sai số mỗi mẫu < 1%).
- **Phân bổ 4 nhóm lỗi:** (1) 1 vế chat – 1 vế chuẩn, (2) cả 2 vế đều chat/không dấu, (3) viết tắt đa nghĩa theo ngữ cảnh (`hp`, `bh`, `tv`, `mk`), (4) bẫy phủ định/thời gian/số lượng/điều kiện.
- **Chống rò rỉ:** chia `dev` / `test` tuyệt đối theo `cluster_id` và xác minh 0 câu trùng sau làm sạch với tập train.

---

## 4. Đặc tả Mô hình, Tiền xử lý và Hành vi API

### 4.1. Tiền xử lý và Trường hợp biên (Train–Serve Consistency)
- Mọi bước train, đánh giá và phục vụ đều gọi chung `TextPreprocessor` trong `src/preprocessing.py`.
- **Làm sạch nhẹ (`clean`):** chuẩn hóa Unicode `NFC`, xóa ký tự vô hình (`\u200b`, `\u200c`, `\u200d`, `\ufeff`), gộp khoảng trắng thừa. **Giữ nguyên** dấu tiếng Việt, chữ hoa/thường, chữ số, dấu câu và cách viết chat.
- **Trường hợp biên:**
  - Nếu `clean(question_1)` hoặc `clean(question_2)` rỗng → API trả lỗi **HTTP 422**.
  - Nếu `clean(question_1) == clean(question_2)` → trả ngay `similarity_score = 1.0`, `is_duplicate = True` không cần gọi encoder.

### 4.2. PhoBERT Cross-Encoder (v2)
- **Đóng gói cặp:** `tokenizer(s1, s2, max_length=256, truncation="longest_first")` (đúng giới hạn tối đa của PhoBERT, tránh cắt cụt hoàn toàn vế thứ hai).
- **Tính đối xứng (`f(A, B) == f(B, A)`):**
  - *Khi huấn luyện:* augment cả hai chiều `(s1, s2)` và `(s2, s1)`.
  - *Khi suy luận:* hỗ trợ cấu hình 1 trong 2 chế độ:
    1. `canonical_sort` (mặc định, tối ưu độ trễ 1 lượt): sắp xếp theo thứ tự từ điển **sau khi làm sạch** `min(s1, s2), max(s1, s2)`.
    2. `bidirectional_avg` (tối ưu độ ổn định cho `check-pair`): chạy 1 batch gồm `[(s1, s2), (s2, s1)]` và lấy trung bình xác suất sau hiệu chỉnh.
- **Hiệu chỉnh xác suất & Chọn ngưỡng:**
  - Fit tham số nhiệt độ `T > 0` (**Temperature Scaling**) trên logit của tập dev để làm mượt phân phối xác suất (giúp tham số `threshold` tùy chỉnh qua API có ý nghĩa thực tế).
  - Giai đoạn 1: chọn ngưỡng tối đa hóa F1 trên dev ViePAWS (hòa F1 chọn ngưỡng cao hơn).
  - Giai đoạn 2: chọn ngưỡng thỏa ràng buộc `FPR <= 10%` trên `data/chat_pairs/dev.jsonl`, tối đa hóa Recall/F1, đồng thời kiểm tra không làm tụt F1 trên dev ViePAWS so với Giai đoạn 1.
- **Artifact & Fingerprint:** tệp metadata đi kèm checkpoint (ví dụ `artifacts/cross_encoder/metadata.json`) lưu: `model_name`, `stage`, `max_length`, `truncation`, `symmetry_mode`, `preprocess_config`, `segmenter`, `temperature`, `threshold` và `fingerprint` (SHA-256). Khi khởi động API, nếu tệp thiếu hoặc fingerprint không khớp với cấu hình đang chạy → **fail-fast** (báo lỗi ngay, không fallback âm thầm).

### 4.3. Hợp đồng REST API (`api/main.py`)
Giữ nguyên hợp đồng endpoint và schema hiện có để không làm gãy client/Demo UI:

| Endpoint | Chế độ mặc định (v1 SBERT) | Chế độ Cross-Encoder v2 (khi bật qua cấu hình/env) |
| :--- | :--- | :--- |
| `GET /health` | Trạng thái API, model SBERT, ngưỡng cosine, số vector FAISS | Bổ sung thông tin chế độ cross-encoder đang bật, ngưỡng và trạng thái sẵn sàng |
| `POST /api/v1/check-pair` | Cosine trên vector SBERT (hoặc `pair_verifier` nếu đặt `VIQP_PAIR_VERIFIER`) | Kiểm tra biên → chấm bằng PhoBERT cross-encoder v2 → so sánh điểm hiệu chỉnh với `threshold` (mặc định hoặc ghi đè từ request) |
| `POST /api/v1/search-duplicates` | FAISS Top-K (hoặc rerank `max(top_k, 20)` ứng viên bằng `pair_verifier`) | FAISS kéo `max(top_k, candidate_k)` ứng viên (`candidate_k` cấu hình `20..50`), rerank theo lô bằng cross-encoder v2 rồi trả về tối đa `top_k` |
| `POST /api/v1/index/add` | Làm sạch, tách từ, mã hóa SBERT, thêm vào FAISS đang chạy | Giữ nguyên hành vi v1 (câu mới có hiệu lực trong tiến trình hiện tại) |

*Lưu ý nút cổ chai recall ở `search-duplicates`:* Khi câu truy vấn chứa teencode/không dấu, tầng FAISS (SBERT v1) có thể không kéo được câu chuẩn lên top-20. Giai đoạn v2 cho phép nâng `candidate_k` (30–50) hoặc bật truy xuất lai (FAISS + BM25/char n-gram) trước khi rerank.

---

## 5. Cấu trúc Dự án (Project Structure)

```text
e:\NLP-4\
├── SPEC.md                          # Đặc tả kỹ thuật chính thức (nguồn chân lý)
├── KIEN_TRUC.md                     # Tài liệu kiến trúc đề xuất v2 & tham chiếu v1
├── DE_XUAT_HE_THONG_SBERT_VIQP.md   # Đề xuất hệ thống ban đầu (v1)
├── tasks/
│   ├── plan.md                      # Kế hoạch triển khai theo giai đoạn
│   └── todo.md                      # Danh sách task chi tiết kèm trạng thái
├── configs/
│   ├── train_config.yaml            # Cấu hình v1 (ViQP, SBERT, FAISS, pair_verifier)
│   └── cross_encoder_config.yaml    # (v2 dự kiến) Cấu hình PhoBERT 2 giai đoạn
├── data/
│   ├── ViePAWS/                     # train.json, dev.json, test.json
│   ├── ViLexNorm/                   # ViLexNorm.csv (+ train/dev/test.csv chính thức cho GĐ2)
│   ├── chat_pairs/                  # (v2 dự kiến) dev.jsonl (200-300), test.jsonl (300-500)
│   ├── hard_pairs.json              # Tập cặp khó tiếng Việt chuẩn
│   └── processed/                   # Parquet ViQP cho v1 (Git-ignored)
├── artifacts/                       # Checkpoints, FAISS index, threshold.json, pair_verifier.json, cross_encoder/
├── reports/                         # Báo cáo EDA, eval_zero_shot, eval_trained, pair_verifier, báo cáo v2
├── src/
│   ├── __init__.py
│   ├── config.py                    # Loader & validator cấu hình YAML
│   ├── preprocessing.py             # TextPreprocessor dùng chung train-serve (+ hàm bỏ dấu augment)
│   ├── eda.py                       # EDA dữ liệu
│   ├── dataset_builder.py           # Pipeline ViQP v1 (Connected Components, BM25)
│   ├── train_sbert.py               # Fine-tune SBERT v1
│   ├── evaluate.py                  # Đánh giá SBERT v1 & chọn ngưỡng cosine
│   ├── indexer.py                   # FAISS IndexFlatIP & metadata
│   ├── pair_verifier.py             # Bộ xác minh PhoBERT đóng băng v1
│   ├── train_pair_verifier.py       # Huấn luyện bộ xác minh v1
│   ├── chat_dataset.py              # (v2 dự kiến) Đọc ViePAWS, lọc ViLexNorm, sinh hard negatives chat & augment bỏ dấu
│   ├── cross_encoder.py             # (v2 dự kiến) Suy luận đối xứng, Temperature Scaling, kiểm tra fingerprint
│   ├── train_cross_encoder.py       # (v2 dự kiến) Fine-tune PhoBERT Giai đoạn 1 & Giai đoạn 2
│   ├── eval_cross_encoder.py        # (v2 dự kiến) Chọn ngưỡng đa tiêu chí & báo cáo test ViePAWS/ViLexNorm/Chat
│   └── inference.py                 # DuplicateDetector hỗ trợ SBERT, pair_verifier và cross-encoder v2
├── api/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic request/response models
│   └── main.py                      # FastAPI endpoints
├── app/
│   └── demo.py                      # Giao diện demo Streamlit
├── tests/
│   ├── conftest.py                  # Shared fixtures, FakeEncoder & FakeCrossEncoder
│   ├── test_config.py
│   ├── test_preprocessing.py
│   ├── test_dataset_builder.py
│   ├── test_evaluate.py
│   ├── test_indexer.py
│   ├── test_pair_verifier.py
│   ├── test_chat_dataset.py         # (v2 dự kiến)
│   ├── test_cross_encoder.py        # (v2 dự kiến)
│   ├── test_inference.py
│   └── test_api.py
├── requirements.txt
├── pyproject.toml                   # Cấu hình ruff & pytest
└── .gitignore
```

---

## 6. Quy ước Mã nguồn (Code Style)

- **Định dạng & Lint:** Tuân thủ `ruff` (độ dài dòng tối đa `100` ký tự, sắp xếp import chuẩn `isort`).
- **Type Hints:** Bắt buộc khai báo đầy đủ cho mọi hàm public, phương thức và dataclass/schema (`from __future__ import annotations`).
- **Tính tất định (Determinism):** Mọi bước chia tập, sinh mẫu âm, augment bỏ dấu và huấn luyện phải nhận `seed: int` rõ ràng.
- **Train–Serve Consistency:** Tuyệt đối không lặp lại logic làm sạch/tách từ ở nhiều nơi; mọi thành phần gọi qua `TextPreprocessor` trong `src/preprocessing.py`.
- **Đặt tên:** `snake_case` cho hàm/biến/file, `PascalCase` cho class/Pydantic model, `UPPER_SNAKE_CASE` cho hằng số và biến môi trường.

---

## 7. Lệnh Chạy Chuẩn (Commands)

Chạy từ thư mục gốc `e:\NLP-4\` trong PowerShell sau khi kích hoạt `.venv`:

```powershell
# 1. Thiết lập môi trường & kiểm tra chất lượng mã nguồn
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ruff check src api app tests
ruff format --check src api app tests
pytest tests/ -v -m "not slow" --cov=src --cov=api --cov-report=term-missing

# 2. Tái lập nền tảng v1 (ViQP + SBERT + FAISS + pair_verifier)
python -m src.eda --output-dir reports/eda
python -m src.dataset_builder --config configs/train_config.yaml
python -m src.evaluate --config configs/train_config.yaml --mode zero-shot
python -m src.train_sbert --config configs/train_config.yaml
python -m src.evaluate --config configs/train_config.yaml --mode trained
python -m src.indexer --config configs/train_config.yaml
python -m src.train_pair_verifier --config configs/train_config.yaml

# 3. Quy trình Cross-Encoder v2 (mục tiêu triển khai)
# Giai đoạn 1: Văn phong chuẩn (ViePAWS + cặp khó chuẩn)
python -m src.train_cross_encoder --config configs/cross_encoder_config.yaml --stage 1
python -m src.eval_cross_encoder --config configs/cross_encoder_config.yaml --stage 1 --split dev

# Giai đoạn 2a: Đo thực trạng checkpoint GĐ1 trên ViLexNorm (đã lọc) & dev câu chat
python -m src.eval_cross_encoder --config configs/cross_encoder_config.yaml --stage 2-eval --split dev

# Giai đoạn 2b (chỉ chạy nếu GĐ2a chưa đạt mốc): Fine-tune bổ sung có kiểm soát
python -m src.train_cross_encoder --config configs/cross_encoder_config.yaml --stage 2
python -m src.eval_cross_encoder --config configs/cross_encoder_config.yaml --stage 2 --split dev

# Đánh giá cuối (sau khi khóa checkpoint, temperature và ngưỡng)
python -m src.eval_cross_encoder --config configs/cross_encoder_config.yaml --split test

# 4. Khởi chạy API & Demo UI
# Chế độ v1 với pair_verifier:
# $env:VIQP_PAIR_VERIFIER = 'artifacts/pair_verifier.json'
# Chế độ v2 với PhoBERT cross-encoder (khi hoàn tất):
# $env:VIQP_CROSS_ENCODER = 'artifacts/cross_encoder/best'
uvicorn api.main:app --host 127.0.0.1 --port 8000
streamlit run app/demo.py --server.port 8501
```

---

## 8. Chiến lược Kiểm thử (Testing Strategy)

- **Framework:** `pytest`, `pytest-cov`, `fastapi.testclient.TestClient` (`httpx`).
- **Mục tiêu độ phủ (Coverage):** `>= 85%` cho các module logic lõi trong `src/` và `api/`.
- **Quy tắc viết test:** Tuân thủ TDD (`RED -> GREEN -> REFACTOR`); dùng `FakeEncoder` / `FakeCrossEncoder` tất định (không gọi mạng, không tải trọng số Hugging Face trong bộ unit/integration test mặc định).

### Phân tầng kiểm thử

| Tầng | Tỷ trọng | Phạm vi | Tốc độ |
| :--- | :---: | :--- | :--- |
| **Unit Tests** | ~75% | Tiền xử lý NFC/NFD, tách từ bật/tắt, hàm bỏ dấu augment, lọc cặp trùng khớp ViLexNorm, sinh hard negatives chat không rò rỉ cụm, augment 2 chiều, đối xứng `canonical_sort`/`bidirectional_avg`, Temperature Scaling, tối ưu ngưỡng đa tiêu chí (ràng buộc FPR), thống kê 597 cặp unseen. | < 2 giây |
| **Integration Tests** | ~20% | `FaissIndexer` + `DuplicateDetector` với `FakeEncoder` / `FakeCrossEncoder`; test đầy đủ endpoint FastAPI qua `TestClient` (HTTP 422 chuỗi rỗng, 2 câu trùng khớp trả `1.0`, đổi thứ tự `question_1`/`question_2` cho cùng điểm, ghi đè `threshold`, rerank top-k, lỗi khởi động khi lệch fingerprint). | < 5 giây |
| **Smoke / E2E (`@pytest.mark.slow`)** | ~5% | Nạp checkpoint thật trên mẫu nhỏ ViePAWS/ViLexNorm/chat để kiểm tra `max_length=256`, `fp16` và độ trễ thực tế (chạy thủ công khi có GPU). | 10–60 giây |

---

## 9. Ranh giới (Boundaries)

### Always Do (Luôn thực hiện)
- Viết test thất bại (RED) trước khi triển khai hành vi mới (GREEN) và chạy `pytest tests/ -v -m "not slow"` cùng `ruff check` sau mỗi thay đổi.
- Khóa cứng checkpoint, tham số Temperature Scaling và ngưỡng trên tập `dev` trước khi chạy bất kỳ phép đo nào trên tập `test`.
- Lọc bỏ cặp trùng khớp sau làm sạch trước khi đo hoặc lấy mẫu train từ ViLexNorm, và luôn kèm mẫu âm `0` phong cách chat khi fine-tune Giai đoạn 2.
- Quản lý bộ nhớ an toàn trong giới hạn **6 GB VRAM** (`fp16`/`bf16`, gradient accumulation khi cần).

### Ask First (Hỏi xác nhận trước)
- Thay đổi mô hình backbone chính (`vinai/phobert-base-v2` hoặc `bkai-foundation-models/vietnamese-bi-encoder`).
- Cài thêm phụ thuộc nặng mới (như Java runtime cho `VnCoreNLP`, Docker, Vector DB ngoài).
- Chạy các lệnh tải model lớn hoặc huấn luyện kéo dài trên GPU.
- Thay đổi hợp đồng API (`api/schemas.py`) hoặc xóa dữ liệu/chỉ mục đã tạo.

### Never Do (Tuyệt đối không làm)
- Không chọn ngưỡng, hiệu chỉnh nhiệt độ hay tinh chỉnh siêu tham số dựa trên tập `test`.
- Không trộn thêm dữ liệu chat/ViLexNorm chỉ gồm nhãn `1` vào tập huấn luyện.
- Không dùng logic tiền xử lý hoặc bộ tách từ khác nhau giữa train và suy luận API.
- Không xóa hoặc skip (`@pytest.mark.skip`) các test đang lỗi để ép build xanh.
- Không commit secrets/API tokens (`.env`, Hugging Face token) hoặc file nhị phân lớn ngoài quy ước Git LFS/ignore.

---

## 10. Tiêu chí Nghiệm thu (Success Criteria — Go/No-Go)

### 10.1. Giai đoạn 1 — Văn phong chuẩn (Điều kiện qua Giai đoạn 2)
- Khóa được bộ tách từ và pipeline làm sạch nhẹ sau khi có kết quả ablation trên dev.
- Có báo cáo đầy đủ trên **test ViePAWS** (precision, recall, F1 cho toàn bộ **1.096 cặp** và riêng **597 cặp unseen**) và trên **cặp khó viết chuẩn** (`hard_pairs` + bản chuẩn của bảng ví dụ).
- Checkpoint Giai đoạn 1 giảm rõ tỷ lệ báo trùng nhầm trên các cặp bẫy logic (phủ định, thời gian, điều kiện) so với baseline SBERT cosine.

### 10.2. Giai đoạn 2 — Teencode, Viết tắt, Không dấu (Tiêu chí Go/No-Go)
- Tập `data/chat_pairs/` đạt quy mô tối thiểu (**200–300 cặp dev**, **300–500 cặp test**, 0 rò rỉ cụm).
- **Mốc đạt chuẩn trên dev/test câu chat:** **Recall >= 90%** trên cặp trùng ý và **FPR <= 10%** trên cặp khác ý (kèm bảng phân rã theo 4 nhóm lỗi).
- **Báo cáo ViLexNorm minh bạch:** công bố tỷ lệ đoán đúng nhãn `1` sau khi lọc cặp trùng khớp, kèm `số cặp sau lọc / tổng số cặp gốc`.
- **Không hồi quy trên tập chuẩn:** F1 trên dev/test ViePAWS đạt tối thiểu mức Giai đoạn 1 và không suy giảm trên cặp khó viết chuẩn.
- Nếu checkpoint Giai đoạn 2 chưa đạt đủ các điều kiện trên: **giữ cấu hình ổn định hiện tại cho demo** và ghi rõ chỉ số còn thiếu trong báo cáo đánh giá.

### 10.3. Hiệu năng, Vận hành và Chất lượng Mã nguồn
- `POST /api/v1/check-pair` (cross-encoder v2): độ trễ `< 50 ms` trên GPU (hoặc `< 200 ms` trên CPU).
- `POST /api/v1/search-duplicates` (chế độ SBERT + FAISS mặc định): `< 50 ms` trên GPU (`< 150 ms` trên CPU); nạp song song SBERT + cross-encoder v2 an toàn trong 6 GB VRAM.
- Toàn bộ unit + integration test xanh (`pytest tests/ -m "not slow"` exit code `0`), độ phủ lõi `>= 85%`, `ruff check` báo `0` lỗi.

---

## 11. Quyết định Đã chốt (Confirmed Decisions)

1. **Kế thừa nền tảng v1:** Giữ nguyên SBERT + FAISS cho truy xuất kho (`search-duplicates`, `index/add`) và `Streamlit` kết nối `FastAPI` cho Demo UI; giữ `pair_verifier` v1 như cấu hình tham chiếu cho đến khi cross-encoder v2 đạt đủ tiêu chí Go/No-Go.
2. **Kiến trúc v2 theo 2 giai đoạn:** Hoàn tất và nghiệm thu PhoBERT cross-encoder trên **2 câu chuẩn văn phong** (Giai đoạn 1) trước khi đo và fine-tune bổ sung cho **teencode/viết tắt/không dấu** (Giai đoạn 2).
3. **Chiến lược xử lý ngôn ngữ chat:** Học viết tắt/teencode/không dấu theo ngữ cảnh bằng dữ liệu cân bằng cả nhãn `0` và nhãn `1` thay vì dùng từ điển thay thế cứng.
4. **Hợp đồng API ổn định:** Tái sử dụng toàn bộ endpoint và cấu trúc dữ liệu hiện có; bật/tắt mô hình qua cấu hình và kiểm tra fingerprint nghiêm ngặt khi khởi động.
