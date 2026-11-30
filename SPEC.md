# Spec: Hệ thống So sánh Hai Câu Tiếng Việt Trùng Ý — Văn phong Chuẩn (PhoBERT Cross-Encoder)

> **Trạng thái:** Đặc tả chính thức cho phiên bản tập trung vào **so sánh 2 câu tiếng Việt văn phong chuẩn có trùng ý hay không** (`1 = Trùng ý`, `0 = Khác ý`). Teencode, viết tắt và câu không dấu nằm **ngoài phạm vi** phiên bản này (để phát triển ở pha sau).
> **Tài liệu kiến trúc:** [KIEN_TRUC.md](KIEN_TRUC.md) · **Hướng dẫn sử dụng:** [README.md](README.md)
> **Môi trường phát triển:** Windows, Python `3.12+`, hỗ trợ CPU hoặc GPU NVIDIA (`fp16` tối ưu cho GPU `6 GB VRAM`).

---

## 1. Mục tiêu và Phạm vi (Objective & Scope)

Xây dựng hệ thống end-to-end **kiểm tra trực tiếp hai câu tiếng Việt viết theo văn phong chuẩn có trùng ý nghĩa hay không** (`Trùng ý` / `Khác ý`). Hệ thống nhận vào hai câu (`question_1`, `question_2`), tiền xử lý nhất quán, chấm xác suất trùng ý bằng **PhoBERT Cross-Encoder** (`vinai/phobert-base-v2`) đã hiệu chỉnh nhiệt độ, so sánh với ngưỡng quyết định $\tau$, và trả kết quả qua REST API (`FastAPI`) cũng như giao diện thử nghiệm (`Streamlit`).

### Phạm vi chức năng (In Scope)

1. **Tiền xử lý nhất quán cho văn phong chuẩn (Train–Serve Consistency):**
   - Dùng một lớp `TextPreprocessor` duy nhất trong [src/preprocessing.py](src/preprocessing.py) cho cả chuẩn bị dữ liệu/huấn luyện offline và suy luận online.
   - Làm sạch nhẹ (`clean`): chuẩn hóa Unicode `NFC`, xóa ký tự vô hình, gộp khoảng trắng thừa; **giữ nguyên** dấu tiếng Việt, chữ hoa/thường, chữ số và dấu câu.
   - Tách từ tiếng Việt cố định (`pyvi` theo cấu hình mặc định) và lưu dấu vết vào `fingerprint` của checkpoint.
2. **Mô hình So sánh Cặp câu (`PhoBERTCrossEncoder`):**
   - Fine-tune `vinai/phobert-base-v2` (`AutoModelForSequenceClassification`, 2 nhãn `0/1`) trên dữ liệu câu văn phong chuẩn, đọc đồng thời hai câu trong một lượt với `max_length = 256` và `truncation = "longest_first"`.
   - Đảm bảo **tính đối xứng** `f(A, B) == f(B, A)` qua chế độ `canonical_sort` (mặc định) hoặc `bidirectional_avg`.
   - Hiệu chỉnh xác suất đầu ra bằng **Temperature Scaling** (`temperature > 0`) và chọn ngưỡng tối ưu trên tập `dev`.
   - Ràng buộc toàn vẹn giữa trọng số, tokenizer và cấu hình tiền xử lý bằng `metadata.json` + mã băm SHA-256 (`fingerprint`), áp dụng **fail-fast** khi nạp checkpoint.
3. **Phục vụ qua REST API và Demo UI:**
   - Cung cấp 2 endpoint trên `FastAPI` ([api/main.py](api/main.py)): `GET /health` và `POST /api/v1/check-pair`.
   - Cung cấp giao diện `Streamlit` ([app/demo.py](app/demo.py)) kết nối qua [app/client.py](app/client.py) để nhập 2 câu, điều chỉnh ngưỡng $\tau$ và xem xác suất, kết luận, độ trễ (`latency_ms`).
4. **Trạng thái hiện tại trong repo:**
   - Repo chứa phần suy luận, API, giao diện demo, bộ test và checkpoint văn phong chuẩn (`stage = 1`) đã lưu tại [artifacts/cross_encoder/best](artifacts/cross_encoder/best).

### Ngoài phạm vi (Out of Scope — Để làm ở pha sau)

- **Teencode, viết tắt, ngôn ngữ chat và câu không dấu:** Chưa xử lý hay đánh giá nhóm dữ liệu chat/teencode/viết tắt/bỏ dấu (bao gồm ViLexNorm, tập câu chat, augment bỏ dấu và fine-tune Giai đoạn 2) trong phiên bản này.
- **Tìm kiếm/truy xuất câu trùng trong kho lớn:** Không bao gồm SBERT Bi-Encoder, chỉ mục FAISS, hay các endpoint `search-duplicates` / `index/add`.
- **Bộ xác minh tuyến tính cũ (`pair_verifier`)** và **từ điển chuẩn hóa teencode cứng (rule-based)**.
- **Hạ tầng triển khai phân tán:** Vector DB ngoài, Docker/Kubernetes production.

---

## 2. Tech Stack và Ràng buộc Tài nguyên

| Thành phần | Công nghệ & Phiên bản mục tiêu | Vai trò trong hệ thống |
| :--- | :--- | :--- |
| **Ngôn ngữ & Môi trường** | Python `3.12+` + `.venv` cục bộ | Tách biệt khỏi Python hệ thống |
| **Deep Learning & Model** | `torch>=2.4`, `transformers>=4.45`, `vinai/phobert-base-v2` | `AutoModelForSequenceClassification` (`num_labels=2`), `max_length=256` |
| **Tách từ Tiếng Việt** | `pyvi>=0.1.1` *(hỗ trợ `underthesea` / `auto`)* | Cố định theo cấu hình (`pyvi`), lưu vào `metadata.json` & fingerprint |
| **Calibration & Toán học** | `numpy>=1.26`, `scipy` (`minimize_scalar`) | Tính xác suất softmax/sigmoid và tối ưu nhiệt độ `T` |
| **API & Giao diện Demo** | `fastapi>=0.115`, `uvicorn>=0.32`, `pydantic>=2.9`, `httpx>=0.27`, `streamlit>=1.39` | Phục vụ `/health`, `/api/v1/check-pair` và giao diện nhập 2 câu |
| **Config & Quality** | `pyyaml>=6.0.2`, `pytest>=8.3`, `pytest-cov>=5.0`, `ruff>=0.7` | Nạp/validate YAML, unit/integration test, lint & format |

**Ràng buộc bộ nhớ khi phục vụ:** Hệ thống chỉ nạp **1 mô hình PhoBERT Cross-Encoder** (~540 MB ở FP32), vận hành an toàn trên GPU `6 GB VRAM` (với `fp16: true`) hoặc trên CPU.

---

## 3. Đặc tả Bài toán Phân loại & Dữ liệu Văn phong Chuẩn

### 3.1. Định nghĩa Nhãn

Bài toán là phân loại nhị phân trên cặp câu tiếng Việt viết chuẩn `(question_1, question_2)`:

- **`1` (Trùng ý):** Hai câu diễn đạt cùng một nội dung hoặc hỏi cùng một thông tin, giữ nguyên đối tượng, điều kiện, mốc thời gian, số lượng và phạm vi.
- **`0` (Khác ý):** Hai câu khác ý định hoặc khác thông tin cốt lõi, kể cả khi giống nhiều từ khóa nhưng đảo phủ định, đổi điều kiện, đổi mốc thời gian/số lượng hoặc khác hành động/chính sách.

| Câu 1 | Câu 2 | Nhãn mong đợi | Lý do |
| :--- | :--- | :---: | :--- |
| `Chưa đóng học phí thì có được đăng ký môn học không?` | `Nếu chưa nộp học phí thì tôi có thể đăng ký môn học không?` | `1` | Cùng điều kiện *"chưa đóng/nộp học phí"* và cùng ý hỏi |
| `Chưa đóng học phí thì có được đăng ký môn học không?` | `Đã đóng học phí thì có được đăng ký môn học không?` | `0` | Thay đổi trạng thái điều kiện (`chưa` vs `đã`) |
| `Tôi có thể đổi mật khẩu tài khoản ở đâu?` | `Hướng dẫn cách thay đổi mật khẩu tài khoản?` | `1` | Cùng mục đích hỏi nơi/cách đổi mật khẩu |
| `Máy tính HP còn thời hạn bảo hành không?` | `Máy tính HP còn được áp dụng đổi trả không?` | `0` | *Bảo hành* và *đổi trả* là hai chính sách khác nhau |
| `Thư viện mở cửa lúc mấy giờ?` | `Thư viện đóng cửa lúc mấy giờ?` | `0` | Cùng chủ đề thư viện nhưng hỏi hai mốc giờ đối lập |

### 3.2. Dữ liệu Huấn luyện & Đánh giá (Offline — Văn phong chuẩn)

Theo cấu hình trong [configs/cross_encoder_config.yaml](configs/cross_encoder_config.yaml):

1. **Dữ liệu chính (`ViePAWS`):** Bộ cặp câu tiếng Việt viết chuẩn (`sentence1`, `sentence2`, `label` thuộc `{0, 1}`) dùng để huấn luyện, chọn checkpoint/ngưỡng trên `dev` và đánh giá trên `test`.
2. **Dữ liệu bổ trợ câu hỏi & cặp khó chuẩn:**
   - Có thể bổ sung câu hỏi viết chuẩn từ **ViQP** (`viqp_train_max_pairs`, mặc định `0`) để tăng độ phủ cấu trúc câu hỏi.
   - Dùng tập cặp khó tiếng Việt viết chuẩn (`hard_pairs`) để kiểm tra khả năng nhận biết bẫy **phủ định, thời gian, số lượng, điều kiện và phạm vi**.
3. **Augment đối xứng & chống rò rỉ:**
   - Huấn luyện cả hai chiều `(A, B)` và `(B, A)` (`bidirectional_augment: true`).
   - Khi đánh giá trên `test`, tách báo cáo riêng cho nhóm cặp hoàn toàn mới (cả hai vế chưa từng xuất hiện trong `train`).

---

## 4. Đặc tả Mô hình, Tiền xử lý và Hành vi API

### 4.1. Tiền xử lý và Trường hợp biên ([src/preprocessing.py](src/preprocessing.py), [src/inference.py](src/inference.py))

Mọi đường dẫn huấn luyện và suy luận đều gọi chung `TextPreprocessor`:

1. **Làm sạch (`clean`):**
   - Chuẩn hóa Unicode về `NFC`.
   - Xóa ký tự vô hình (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u00ad`).
   - Gộp khoảng trắng liên tiếp thành 1 dấu cách và `.strip()`.
   - Áp dụng `.lower()` chỉ khi `lowercase: true` (mặc định cấu hình là `false` để giữ nguyên tín hiệu chữ hoa/tên riêng cho PhoBERT).
2. **Xử lý đầy đủ (`process`):**
   - Gọi `clean(text)` → nếu rỗng trả `""`.
   - Nếu `use_word_segmentation: true`, gọi tokenizer tiếng Việt đã khóa (`pyvi` theo cấu hình mặc định) và chuẩn hóa lại khoảng trắng.
   - Nếu `prefix` khác rỗng, ghép tiền tố vào đầu chuỗi.
3. **Trường hợp biên khi kiểm tra cặp (`check_pair`):**
   - Nếu `question_1` hoặc `question_2` rỗng hoặc chỉ chứa khoảng trắng/ký tự vô hình sau làm sạch → từ chối bằng **HTTP 422** (ở tầng Pydantic `CheckPairRequest` và tầng `DuplicateDetector.check_pair`).
   - Nếu `threshold` truyền vào ngoài `[0.0, 1.0]` hoặc không hữu hạn (`NaN`/`Inf`) → báo lỗi **HTTP 422**.
   - Nếu `clean(question_1) == clean(question_2)` (hoặc `process(question_1) == process(question_2)` trong `PhoBERTCrossEncoder.predict`) → trả ngay `similarity_score = 1.0`, `is_duplicate = (1.0 >= active_threshold)` mà không cần chạy mô hình.

### 4.2. Đặc tả PhoBERT Cross-Encoder ([src/cross_encoder.py](src/cross_encoder.py))

- **Kiến trúc:** `AutoModelForSequenceClassification` với `vinai/phobert-base-v2` (`num_labels = 2`).
- **Đóng gói đầu vào:** `tokenizer(left, right, padding=True, truncation=truncation, max_length=max_length, return_tensors="pt")`, mặc định `max_length = 256` và `truncation = "longest_first"` để hai câu tương tác trực tiếp qua cross-attention và không cắt cụt hoàn toàn vế thứ hai.
- **Tính đối xứng (`symmetry_mode`):**
  - `canonical_sort` *(mặc định)*: với cặp đã tiền xử lý `(a, b)`, chuẩn hóa thứ tự `min(a, b), max(a, b)` rồi suy luận 1 lượt.
  - `bidirectional_avg`: suy luận cả `(a, b)` và `(b, a)` rồi lấy trung bình cộng xác suất sau Temperature Scaling.
- **Hiệu chỉnh xác suất (`Temperature Scaling`) & Ngưỡng:**
  - `fit_temperature(logits, labels)` tối ưu `T` trong `[0.05, 20.0]` theo NLL trên tập `dev` (rơi về `1.0` nếu tập đầu vào chỉ có 1 lớp).
  - `logits_to_probs(logits, temperature)` chuyển logits shape `(N, 2)` (hoặc `(N,)`) thành xác suất thuộc nhãn `1` trong `[0.0, 1.0]`.
  - Chọn ngưỡng mặc định tối đa hóa F1 trên tập `dev` văn phong chuẩn (nếu hòa F1 ưu tiên ngưỡng cao hơn để hạn chế báo trùng nhầm).
- **Metadata & Kiểm tra toàn vẹn (`CrossEncoderMetadata`):**
  - Tệp `metadata.json` đi kèm checkpoint lưu: `artifact_version` (`1`), `model_name`, `stage`, `max_length`, `truncation`, `symmetry_mode`, `preprocess_config`, `segmenter`, `temperature`, `threshold`, `fingerprint` (SHA-256).
  - `compute_cross_encoder_fingerprint(...)` băm trọng số (`model.safetensors` hoặc `pytorch_model.bin`), `config.json`, các tệp tokenizer hiện diện, cấu hình tiền xử lý, `segmenter` và đầu ra mẫu của `TextPreprocessor`.
  - Khi gọi `PhoBERTCrossEncoder.load(...)`: nếu thiếu `metadata.json`, sai `artifact_version`, lệch bất kỳ tham số cấu hình/segmenter/tiền xử lý nào, hoặc không khớp `fingerprint` → **fail-fast** (`FileNotFoundError` hoặc `ValueError`), không fallback âm thầm.
- **Trạng thái checkpoint hiện có trong repo:** [artifacts/cross_encoder/best/metadata.json](artifacts/cross_encoder/best/metadata.json) (`stage = 1`, `segmenter = "pyvi"`, `symmetry_mode = "canonical_sort"`, `max_length = 256`, `temperature = 2.0109310205867534`, `threshold = 0.8425540924072266`).

### 4.3. Hợp đồng REST API ([api/main.py](api/main.py), [api/schemas.py](api/schemas.py))

Biến môi trường cấu hình:
- `VIQP_CROSS_ENCODER_CONFIG`: đường dẫn file YAML cấu hình (mặc định `configs/cross_encoder_config.yaml`).
- `VIQP_CROSS_ENCODER`: ghi đè thư mục checkpoint cần nạp (nếu không đặt sẽ dùng `model.best_model_dir` trong YAML).
- `VIQP_API_URL`: URL backend cho giao diện Streamlit (mặc định `http://127.0.0.1:8000`).

| Endpoint | Method | Request Body | Response Schema | Hành vi |
| :--- | :--- | :--- | :--- | :--- |
| `/health` | `GET` | — | `HealthResponse`: `status`, `model_name`, `threshold` | Trả trạng thái sẵn sàng, tên model và ngưỡng mặc định từ checkpoint (`503` nếu detector chưa khởi tạo) |
| `/api/v1/check-pair` | `POST` | `CheckPairRequest`: `question_1` (str), `question_2` (str), `threshold` (float \| null, `[0.0, 1.0]`) | `CheckPairResponse`: `question_1`, `question_2`, `similarity_score`, `is_duplicate`, `threshold`, `latency_ms` | Làm sạch đầu vào, kiểm tra biên, chấm xác suất trùng ý bằng `DuplicateDetector.check_pair`, trả điểm, kết luận và độ trễ tính bằng ms |

---

## 5. Cấu trúc Dự án (Project Structure)

```text
e:\NLP-4\
├── SPEC.md                          # Đặc tả kỹ thuật chính thức (tài liệu này)
├── KIEN_TRUC.md                     # Tài liệu kiến trúc hệ thống so sánh 2 câu
├── README.md                        # Hướng dẫn cài đặt và chạy dự án
├── configs/
│   └── cross_encoder_config.yaml    # Cấu hình tiền xử lý, model, dữ liệu, train & eval
├── artifacts/
│   └── cross_encoder/
│       └── best/                    # Checkpoint PhoBERT Cross-Encoder + metadata.json
├── src/
│   ├── __init__.py
│   ├── config.py                    # Loader & validator cấu hình YAML (CrossEncoderAppConfig)
│   ├── preprocessing.py             # TextPreprocessor (chuẩn hóa NFC, tách từ pyvi/underthesea)
│   ├── cross_encoder.py             # PhoBERTCrossEncoder, Temperature Scaling, SHA-256 fingerprint
│   └── inference.py                 # DuplicateDetector (check_pair) & CrossEncoderProtocol
├── api/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic models: HealthResponse, CheckPairRequest, CheckPairResponse
│   └── main.py                      # FastAPI app (/health, /api/v1/check-pair)
├── app/
│   ├── __init__.py
│   ├── client.py                    # DetectorApiClient (httpx) gọi /health và /api/v1/check-pair
│   └── demo.py                      # Giao diện demo Streamlit so sánh 2 câu
├── tests/
│   ├── conftest.py                  # Fixtures dùng chung & FakeCrossEncoder tất định
│   ├── test_config.py               # Kiểm thử load/validate cấu hình YAML
│   ├── test_preprocessing.py        # Kiểm thử chuẩn hóa NFC/NFD, tách từ
│   ├── test_cross_encoder.py        # Kiểm thử đối xứng, Temperature Scaling, save/load & fingerprint
│   ├── test_inference.py            # Kiểm thử DuplicateDetector.check_pair & biên/ngưỡng
│   ├── test_api.py                  # Kiểm thử FastAPI endpoints qua TestClient
│   └── test_demo_client.py          # Kiểm thử DetectorApiClient với httpx.MockTransport
├── requirements.txt                 # Danh sách thư viện phụ thuộc
├── pyproject.toml                   # Cấu hình ruff & pytest
└── .gitignore
```

*Ghi chú:* [src/config.py](src/config.py) và [src/preprocessing.py](src/preprocessing.py) vẫn giữ một số thành phần chờ/tương thích (như `load_config`, `CrossEncoderStage2TrainingConfig`, `remove_vietnamese_diacritics`); luồng chạy chính hiện tại chỉ dùng `CrossEncoderAppConfig` (`stage1`) từ [configs/cross_encoder_config.yaml](configs/cross_encoder_config.yaml).

---

## 6. Quy ước Mã nguồn (Code Style)

- **Định dạng & Lint:** Tuân thủ `ruff` (độ dài dòng tối đa `100` ký tự, rule `E`, `F`, `I`, `W`, `UP`, `B`, `target-version = "py312"`).
- **Type Hints:** Khai báo đầy đủ kiểu cho hàm public, phương thức và dataclass/schema với `from __future__ import annotations`.
- **Train–Serve Consistency:** Không sao chép logic làm sạch/tách từ sang API hay UI; mọi xử lý văn bản phải đi qua `TextPreprocessor` trong [src/preprocessing.py](src/preprocessing.py).
- **Đặt tên:** `snake_case` cho hàm/biến/file, `PascalCase` cho class/Pydantic model, `UPPER_SNAKE_CASE` cho hằng số và biến môi trường.

---

## 7. Lệnh Chạy Chuẩn (Commands)

Chạy từ thư mục gốc `e:\NLP-4\` trong PowerShell sau khi kích hoạt `.venv`:

```powershell
# 1. Thiết lập môi trường
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Kiểm tra chất lượng mã nguồn & chạy test
ruff check src api app tests
ruff format --check src api app tests
pytest tests/ -v -m "not slow" --cov=src --cov=api --cov=app --cov-report=term-missing

# 3. Khởi chạy FastAPI backend (Terminal 1)
# (Tùy chọn) Chỉ định cấu hình hoặc checkpoint khác mặc định:
# $env:VIQP_CROSS_ENCODER_CONFIG = 'configs/cross_encoder_config.yaml'
# $env:VIQP_CROSS_ENCODER = 'artifacts/cross_encoder/best'
uvicorn api.main:app --host 127.0.0.1 --port 8000

# 4. Khởi chạy Streamlit Demo UI (Terminal 2)
# (Tùy chọn) $env:VIQP_API_URL = 'http://127.0.0.1:8000'
streamlit run app/demo.py --server.port 8501
```

---

## 8. Chiến lược Kiểm thử (Testing Strategy)

- **Framework:** `pytest`, `pytest-cov`, `fastapi.testclient.TestClient`, `httpx.MockTransport`.
- **Mục tiêu độ phủ (Coverage):** `>= 85%` cho logic lõi trong `src/`, `api/`, `app/client.py`.
- **Nguyên tắc:** Giữ unit/integration test chạy hoàn toàn offline, tất định, không tải model từ Hugging Face trong suite mặc định (dùng `FakeCrossEncoder`, `_FakeTokenizer`, `_FakeHFClassifier`).

| Tầng kiểm thử | Tệp kiểm thử hiện có | Phạm vi kiểm tra |
| :--- | :--- | :--- |
| **Unit Tests** | `test_config.py`, `test_preprocessing.py`, `test_cross_encoder.py`, `test_inference.py`, `test_demo_client.py` | Validate YAML, NFC/NFD, xóa ký tự vô hình, tách từ `pyvi`/`underthesea`/`auto`, đối xứng `canonical_sort`/`bidirectional_avg`, `fit_temperature` & `logits_to_probs`, SHA-256 `fingerprint` fail-fast, biên chuỗi rỗng/trùng khớp/ngưỡng `DuplicateDetector`, client HTTP error handling |
| **Integration Tests** | `test_api.py` | Kiểm tra đầy đủ `GET /health` và `POST /api/v1/check-pair` qua `TestClient` (HTTP 422 đầu vào rỗng hoặc `threshold > 1.0`, cặp trùng khớp trả `1.0`, ghi đè `threshold`, đo `latency_ms`) |
| **Smoke / E2E (`@pytest.mark.slow`)** | *(chạy thủ công khi có checkpoint & GPU)* | Nạp checkpoint thật tại `artifacts/cross_encoder/best`, xác minh độ trễ và đầu ra trên cặp câu văn phong chuẩn & cặp bẫy logic chuẩn |

---

## 9. Ranh giới (Boundaries)

### Always Do (Luôn thực hiện)
- Chạy `pytest tests/ -v -m "not slow"` và `ruff check src api app tests` sau mỗi thay đổi mã nguồn.
- Cập nhật lại `metadata.json` (kèm `fingerprint`) thông qua `PhoBERTCrossEncoder.save_metadata` hoặc `save_artifacts` mỗi khi thay đổi trọng số, tokenizer hoặc cấu hình tiền xử lý.
- Khóa cứng checkpoint, `temperature` và `threshold` trên tập `dev` trước khi đánh giá trên `test` trong quy trình huấn luyện offline.
- Đảm bảo an toàn VRAM (`fp16` trên GPU `6 GB VRAM`) khi nạp hoặc fine-tune `vinai/phobert-base-v2`.

### Ask First (Hỏi xác nhận trước)
- Mở rộng phạm vi sang teencode, viết tắt hoặc câu không dấu (pha sau).
- Thay đổi backbone `vinai/phobert-base-v2` hoặc thay đổi bộ tách từ cố định (`pyvi`).
- Thay đổi hợp đồng REST API ([api/schemas.py](api/schemas.py)) hoặc xóa checkpoint trong [artifacts/cross_encoder/best](artifacts/cross_encoder/best).
- Cài thêm phụ thuộc nặng (như Java runtime cho `VnCoreNLP`, Docker, Vector DB) hoặc chạy tác vụ huấn luyện kéo dài trên GPU.

### Never Do (Tuyệt đối không làm)
- Không chọn ngưỡng, hiệu chỉnh `temperature` hay tinh chỉnh siêu tham số trên tập `test`.
- Không dùng logic tiền xử lý/tách từ khác nhau giữa huấn luyện và phục vụ API.
- Không bỏ qua lỗi lệch `fingerprint` hoặc skip test đang lỗi để ép build xanh.
- Không commit secrets/API tokens (`.env`, HF token).

---

## 10. Tiêu chí Nghiệm thu (Success Criteria)

1. **Chức năng & Hợp đồng API:**
   - `GET /health` trả về `status = "ok"`, `model_name`, `threshold`.
   - `POST /api/v1/check-pair` trả kết quả đúng schema, đảm bảo tính đối xứng `f(A, B) == f(B, A)`, câu trùng sau làm sạch trả `1.0`, câu rỗng trả HTTP `422`, ghi đè `threshold` hoạt động chính xác.
   - Giao diện Streamlit (`app/demo.py`) kết nối được API, hiển thị rõ xác suất trùng ý, kết luận `Trùng ý / Khác ý` và độ trễ.
2. **Chất lượng mô hình trên văn phong chuẩn (đánh giá offline khi train/cập nhật checkpoint):**
   - Có báo cáo đầy đủ Precision, Recall, F1 trên tập `test` ViePAWS (toàn bộ và nhóm cặp mới hoàn toàn chưa xuất hiện trong `train`).
   - Giảm rõ tỷ lệ báo trùng nhầm trên các cặp bẫy logic viết chuẩn (phủ định, thời gian, số lượng, điều kiện).
3. **Hiệu năng & Chất lượng mã nguồn:**
   - Độ trễ `POST /api/v1/check-pair`: `< 50 ms` trên GPU (`< 200 ms` trên CPU).
   - Toàn bộ test không đánh dấu `slow` xanh (`exit code 0`), độ phủ lõi `>= 85%`, `ruff check` và `ruff format --check` báo `0` lỗi.

---

## 11. Quyết định Đã chốt (Confirmed Decisions)

1. **Tập trung văn phong chuẩn trước:** Phiên bản hiện tại giải quyết trọn vẹn bài toán so sánh 2 câu tiếng Việt viết chuẩn có trùng ý hay không; các biến thể teencode, viết tắt, không dấu được xếp **ngoài phạm vi** để làm ở pha mở rộng sau.
2. **Kiến trúc PhoBERT Cross-Encoder:** Dùng `vinai/phobert-base-v2` đọc đồng thời 2 câu qua `POST /api/v1/check-pair` thay cho kiến trúc tìm kiếm kho SBERT + FAISS.
3. **Chiến lược đối xứng & hiệu chỉnh:** Đảm bảo bất biến hoán vị đầu vào qua `canonical_sort` (hoặc `bidirectional_avg`), hiệu chỉnh xác suất bằng Temperature Scaling và dùng ngưỡng tối ưu gắn liền checkpoint.
4. **Toàn vẹn cấu hình Train–Serve:** Ràng buộc chặt trọng số, tokenizer và `TextPreprocessor` bằng SHA-256 `fingerprint` trong `metadata.json` với cơ chế fail-fast khi khởi động.
