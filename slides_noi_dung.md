# Nội dung Slide Báo cáo: Kiểm tra Câu trùng lặp Tiếng Việt (PhoBERT Cross-Encoder)

---

## Slide 1: Bài toán (Lý do chọn & Mục tiêu)

- **Bài toán:** Kiểm tra cặp câu tiếng Việt có trùng ý nghĩa hay không (*Vietnamese Paraphrase / Duplicate Question Detection*).
- **Lý do chọn:**
  - Tiếng Việt có nhiều cách diễn đạt đồng nghĩa nhưng rất nhạy cảm với **đảo vai trò** (chủ động ↔ bị động, tráo chủ–vị), **phủ định / phủ định kép**, **mốc thời gian** và **điều kiện**.
  - Các phương pháp so khớp từ khóa bề mặt dễ bị đánh lừa khi hai câu trùng nhiều từ nhưng trái nghĩa (đặc biệt trên các cặp đối kháng kiểu `PAWS`).
- **Mục tiêu:**
  - Huấn luyện mô hình **PhoBERT Cross-Encoder** (`vinai/phobert-base-v2`) đạt độ chính xác cao trên dữ liệu đối kháng `ViePAWS`.
  - Hiệu chỉnh xác suất tin cậy (*Temperature Scaling* + tối ưu ngưỡng `τ*`).
  - Đóng gói thành **FastAPI** + **Streamlit Web Demo** hỗ trợ kiểm tra trực tiếp và chọn nhiều phiên bản mô hình.

---

## Slide 2: Phạm vi

- **Trong phạm vi:**
  - Phân loại nhị phân (`1`: trùng ý, `0`: khác ý) cho từng cặp câu tiếng Việt chuẩn chính tả (có dấu).
  - Tiền xử lý tách từ tiếng Việt (`pyvi`), giữ nguyên chữ hoa/thường (`lowercase: false`), giới hạn `max_length = 256` token cho cả cặp câu (`truncation: longest_first`).
  - Suy luận đối xứng hai chiều (`bidirectional_avg`) để kết quả không phụ thuộc thứ tự Câu 1 – Câu 2.
- **Ngoài phạm vi (phiên bản hiện tại):**
  - Văn bản teencode, viết tắt, sai chính tả nặng hoặc không dấu.
  - Bài toán truy hồi (*retrieval*) trên kho dữ liệu hàng triệu câu (hệ thống tập trung vào khâu Cross-Encoder chấm điểm cặp trực tiếp).

---

## Slide 3: Kiến trúc tổng thể

```text
[Câu 1, Câu 2]
      │
      ▼  Tiền xử lý (pyvi word segmentation, giữ hoa/thường)
[Cross-Encoder: vinai/phobert-base-v2]
      │  (Chạy 2 chiều (A, B) & (B, A) -> bidirectional_avg)
      ▼
[Hiệu chuẩn hậu huấn luyện]
      │  Temperature Scaling (T = 1.2691) + Ngưỡng quyết định (τ* = 0.4269)
      ▼
[FastAPI (/health, /models, /api/v1/check-pair)] ◄──► [Streamlit UI (app/demo.py)]
```

- **Tiền xử lý (`src/preprocessing.py`):** Tách từ bằng `pyvi` để khớp với đặc trưng từ vựng của PhoBERT.
- **Lõi mô hình (`src/cross_encoder.py`, `src/inference.py`):** PhoBERT Cross-Encoder đưa cả 2 câu vào cùng 1 chuỗi để *self-attention* đối chiếu chéo từng token.
- **Serving & UI (`api/main.py`, `app/demo.py`):** Backend `FastAPI` nạp sẵn các phiên bản mô hình, frontend `Streamlit` cho phép chọn mô hình, chỉnh ngưỡng `τ`, xem xác suất trùng ý và độ trễ (`ms`).

---

## Slide 3.1: Chi tiết Tiền xử lý (`src/preprocessing.py` — `TextPreprocessor`)

Dữ liệu ở cả lúc **huấn luyện** và **suy luận/serving** đều đi qua cùng một bộ `TextPreprocessor` (được kiểm tra khớp cấu hình qua `fingerprint` trong `metadata.json`):

1. **Chuẩn hóa Unicode (`NFC`):** Đưa toàn bộ văn bản về dạng dựng sẵn `NFC` (`unicodedata.normalize("NFC", text)`) để thống nhất dấu tiếng Việt.
2. **Loại bỏ ký tự ẩn & chuẩn hóa khoảng trắng:** Xóa các ký tự vô hình (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u00ad`), gộp nhiều khoảng trắng liên tiếp thành 1 dấu cách và `strip()` hai đầu.
3. **Giữ nguyên chữ hoa/thường (`lowercase: false`):** Bảo toàn thông tin tên riêng, danh từ riêng phù hợp với `vinai/phobert-base-v2`.
4. **Tách từ tiếng Việt (`pyvi`):** Chạy `ViTokenizer.tokenize` (`use_word_segmentation: true`, `tokenizer_backend: "pyvi"`) để nối từ ghép bằng dấu gạch dưới `_` (ví dụ: `"học sinh"` → `"học_sinh"`), sau đó chuẩn hóa lại khoảng trắng.
5. **Ghép cặp & Tokenize (`PhoBERT`):** Không dùng tiền tố (`prefix: ""`). Tokenizer mã hóa cặp `(text_a, text_b)` với `max_length = 256` và `truncation = "longest_first"`.

---

## Slide 3.2: Pipeline Huấn luyện & Suy luận

### 1. Pipeline Huấn luyện (`src/train_cross_encoder_v2.py`)
```text
[train / dev / test JSON]
        │
        ▼  TextPreprocessor + bidirectional_augment (tập train) + type_loss_weights
[Fine-tune PhoBERT Cross-Encoder]
        │  4 epochs | lr=2e-5 | batch=4, grad_accum=8 | fp16 | label_smoothing=0.05
        ▼  Eval 2 lần/epoch (dev ROC-AUC) → Lưu ngay checkpoint tốt nhất xuống đĩa
[Hiệu chuẩn hậu huấn luyện]
        │  Fit Temperature Scaling (T) trên dev + Quét ngưỡng tối ưu τ* ∈ [0.35, 0.65]
        ▼
[Đánh giá cuối trên dev/test + Lưu metadata.json & báo cáo JSON]
```

### 2. Pipeline Suy luận & Serving (`src/inference.py` → `api/main.py` → `app/demo.py`)
1. **Nhận cặp câu:** Người dùng nhập `(Câu 1, Câu 2)`, chọn mô hình (`lan1_v2` / `lan2_v2`) và ngưỡng `τ` trên **Streamlit** → gửi `POST /api/v1/check-pair` tới **FastAPI**.
2. **Tiền xử lý & Fast-path:** Chạy `TextPreprocessor` cho cả 2 câu; nếu giống hệt nhau sau tiền xử lý thì trả thẳng `similarity_score = 1.0`.
3. **Chấm điểm đối xứng (`bidirectional_avg`):** Đưa đồng thời `(A, B)` và `(B, A)` qua PhoBERT Cross-Encoder, chia logits cho `T` rồi lấy trung bình xác suất hai chiều.
4. **Kết luận:** So sánh `similarity_score >= τ` → trả về `is_duplicate` (`Trùng ý` / `Khác ý`) kèm `latency_ms`.

---

## Slide 4: Công cụ và Thư viện

- **Ngôn ngữ & Nền tảng:** Python `>= 3.12`, PyTorch `>= 2.4.0` (hỗ trợ CUDA `fp16` + `gradient_checkpointing`).
- **NLP & Machine Learning:**
  - `transformers` (`vinai/phobert-base-v2`), `sentence-transformers`, `datasets`, `accelerate`.
  - `pyvi` (tách từ tiếng Việt), `scikit-learn`, `numpy`, `pandas`.
- **API & Giao diện Demo:** `fastapi`, `uvicorn`, `pydantic`, `streamlit`, `httpx`.
- **Quản lý cấu hình & Kiểm thử:** `pyyaml`, `pytest`, `ruff`.

---

## Slide 5: Dataset

- **Bộ dữ liệu chính — `data/lan1` (`ViePAWS`):**
  - `train`: **8.860** cặp gốc (sau tăng cường 2 chiều `bidirectional_augment`: **17.707** mẫu).
  - `dev`: **1.106** cặp (`565` nhãn `0` / `541` nhãn `1`).
  - `test`: **1.096** cặp (`550` nhãn `0` / `546` nhãn `1`), gồm 4 nhóm:
    - `p` (*Paraphrase*, nhãn `1`): **546** cặp
    - `np__role_permutation` (đảo vai trò, nhãn `0`): **192** cặp
    - `np__action_permutation` (đổi hành động, nhãn `0`): **179** cặp
    - `np__context_permutation` (đổi ngữ cảnh, nhãn `0`): **179** cặp
- **Bộ kiểm thử điểm yếu — `data/hard_pairs.json`:** **69** bộ 3 (**138** cặp câu ngắn đời thường giàu bẫy logic thuộc 5 nhóm: `negation`, `time`, `quantity`, `condition`, `scope`).

---

## Slide 6: Baseline (`lan0` — PhoBERT gốc chưa fine-tune)

- **Thiết lập:** `vinai/phobert-base-v2` với head phân loại khởi tạo ngẫu nhiên (`seed = 42`), chưa fine-tune; đánh giá trên `data/lan1/test.json` (`1.096` mẫu, `cpu`, `221.43s`, ngưỡng `0.5000`).
- **Kết quả tổng thể:**
  - **Accuracy:** `49.73%` | **F1-score:** `0.4846`
  - **Precision:** `0.4952` | **Recall:** `0.4744`
  - **ROC-AUC:** `0.4884` | **PR-AUC:** `0.5052`
  - **Confusion Matrix:** `TP = 259, FP = 264, TN = 286, FN = 287`
- **Phân rã theo `type`:**
  - `np__context_permutation`: `55.31%` (`99/179`)
  - `np__action_permutation`: `52.51%` (`94/179`)
  - `np__role_permutation`: `48.44%` (`93/192`)
  - `p`: `47.44%` (`259/546`)
- **Kết luận:** Mô hình gốc chưa fine-tune hoạt động tương đương đoán ngẫu nhiên (~50%), cần fine-tune chuyên biệt cho bài toán so khớp cặp câu.

---

## Slide 7: Sau Fine-tuning (`lan1_v2`)

- **Cấu hình huấn luyện:** 4 epochs (`cuda`, `fp16`, `lr = 2e-5`, `batch_size = 4`, `grad_accum_steps = 8`), `bidirectional_augment: true`, `symmetry_mode: bidirectional_avg`, `label_smoothing: 0.05`, tăng trọng số loss `1.4` cho nhóm khó `np__role_permutation`. Chọn checkpoint tốt nhất theo `dev ROC-AUC` (`0.9809` ở Epoch 3.0), hiệu chuẩn `T = 1.2691`, ngưỡng `τ* = 0.4269`.
- **Kết quả so sánh trên `ViePAWS test` (`1.096` mẫu):**

| Chỉ số | `lan0` (`@0.5000`) | `lan1_v2` (`@0.4269`) | `lan1_v2` (`@0.5000`) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | `49.73%` | **`93.89%`** | **`94.07%`** |
| **Precision** | `49.52%` | `91.80%` | `92.12%` |
| **Recall** | `47.44%` | `96.34%` | `96.34%` |
| **F1-score** | `48.46%` | **`94.01%`** | **`94.18%`** |
| **ROC-AUC** | `0.4884` | **`0.9813`** | **`0.9813`** |

- **Phân rã theo `type` (`@0.4269`) & Tổng quát hóa:**
  - `p`: **`96.34%`** (`526/546`) · `np__context_permutation`: **`94.97%`** (`170/179`) · `np__action_permutation`: **`92.74%`** (`166/179`) · `np__role_permutation`: **`86.98%`** (`167/192`).
  - Nhóm câu `unseen` (597 mẫu) đạt **`94.81%`** Accuracy (cao hơn nhóm `seen` `92.79%`) → không bị học vẹt.
- **Điểm yếu còn lại (động lực cho Lần 2):** Trên bộ bẫy suy luận `data/hard_pairs.json` (`138` cặp), mô hình đạt **`75.36%`** (`104/138`, `34` lỗi), tập trung ở quy đổi mốc thời gian (`time`: `65.62%`) và phủ định / phủ định kép (`negation`: `70.45%`).

---

## Slide 8: Ví dụ Minh họa — Trước sai (`lan0`) → Sau đúng (`lan1_v2`)

- **Nhãn `0` (`np__action_permutation`) — `lan0` báo trùng nhầm (`score = 0.5362`), `lan1_v2` bắt đúng khác ý:**
  - **S1:** *"Ông **học** hóa học tại đại học Sorbonne ở Paris; ở Đức hóa học hữu cơ và toán."*
  - **S2:** *"Ông **giảng dạy** hóa học tại đại học Sorbonne ở Paris; ở Đức hóa học hữu cơ và toán."*
- **Nhãn `0` (`np__action_permutation`) — `lan0` báo trùng nhầm (`score = 0.5443`), `lan1_v2` bắt đúng khác ý:**
  - **S1:** *"Mục sư Ông Văn Huyên cũng **tham gia** việc biên soạn bản Điều lệ của giáo hội năm 1928, sau đó là bản Dự thảo Hiến chương năm 1971."*
  - **S2:** *"Mục sư Ông Văn Huyên cũng **giám sát** việc biên soạn bản Điều lệ của giáo hội năm 1928, sau đó là bản Dự thảo Hiến chương năm 1971."*
- **Nhãn `1` (`p`) — `lan0` bỏ sót (`score = 0.4542`), `lan1_v2` nhận đúng trùng ý:**
  - **S1:** *"Rất nhiều nhân vật trong One Piece **nghĩ** Chopper là tanuki (gấu trúc) khi cậu ở dạng Brain Point."*
  - **S2:** *"Rất nhiều nhân vật trong One Piece **cho rằng** Chopper là tanuki (gấu trúc) khi cậu ở dạng Brain Point."*
- **Nhãn `1` (`p`) — `lan0` bỏ sót (`score = 0.4614`), `lan1_v2` nhận đúng trùng ý:**
  - **S1:** *"Dolichopeza danbulla là một loài ruồi **trong** họ Ruồi hạc (Tipulidae)."*
  - **S2:** *"Dolichopeza danbulla là một loài ruồi **thuộc** họ Ruồi hạc (Tipulidae)."*
