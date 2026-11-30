# Kiến trúc Hệ thống So sánh Hai Câu Tiếng Việt Trùng Ý (Văn phong Chuẩn)

> **Trạng thái hiện hành:** Repo triển khai kiến trúc **PhoBERT Cross-Encoder** (`vinai/phobert-base-v2`) cho bài toán **so sánh trực tiếp hai câu tiếng Việt văn phong chuẩn có trùng ý nghĩa hay không** (`POST /api/v1/check-pair`). Các trường hợp **teencode, viết tắt, ngôn ngữ chat và câu không dấu** nằm ngoài phạm vi phiên bản này (sẽ mở rộng ở pha sau).
> **Đặc tả kỹ thuật:** [SPEC.md](SPEC.md) · **Cấu hình mặc định:** [cross_encoder_config.yaml](configs/cross_encoder_config.yaml)

Người dùng nhập **Câu hỏi 1** và **Câu hỏi 2** viết theo tiếng Việt chuẩn. Khi nhấn **Kiểm tra cặp câu hỏi**, hệ thống trả về **xác suất trùng ý**, kết luận **Trùng ý** hoặc **Khác ý** theo ngưỡng $\tau$, cùng độ trễ xử lý (`latency_ms`).

---

## 1. Tổng quan Kiến trúc Hệ thống

Hệ thống được tổ chức gọn thành 4 tầng tách biệt rõ trách nhiệm:

1. **Tầng Giao diện Demo (`app/`):** Giao diện web `Streamlit` ([demo.py](app/demo.py)) gọi REST API qua HTTP client `DetectorApiClient` ([client.py](app/client.py)).
2. **Tầng REST API (`api/`):** Ứng dụng `FastAPI` ([main.py](api/main.py)) xác thực đầu vào/đầu ra bằng `Pydantic` ([schemas.py](api/schemas.py)) và điều phối suy luận qua `DuplicateDetector`.
3. **Tầng Suy luận & Xử lý Ngôn ngữ (`src/`):** `DuplicateDetector` ([inference.py](src/inference.py)) kết hợp `TextPreprocessor` ([preprocessing.py](src/preprocessing.py)) và `PhoBERTCrossEncoder` ([cross_encoder.py](src/cross_encoder.py)) đọc cấu hình từ [config.py](src/config.py).
4. **Tầng Artifact & Cấu hình (`configs/`, `artifacts/`):** File YAML [cross_encoder_config.yaml](configs/cross_encoder_config.yaml) và thư mục checkpoint văn phong chuẩn [artifacts/cross_encoder/best](artifacts/cross_encoder/best) đi kèm `metadata.json` chứa nhiệt độ hiệu chỉnh, ngưỡng mặc định và dấu vân tay SHA-256.

---

## 2. Luồng Khởi động và Xử lý Yêu cầu

```mermaid
flowchart TB
    subgraph Startup["Khởi động FastAPI (lifespan)"]
        CFG["configs/cross_encoder_config.yaml"] --> LOADC["load_cross_encoder_config"]
        LOADC --> PREP_INIT["TextPreprocessor (pyvi, NFC, giữ hoa/thường)"]
        CKPT["artifacts/cross_encoder/best + metadata.json"] --> FP["Kiểm tra config, segmenter & SHA-256 fingerprint"]
        PREP_INIT --> FP
        FP -->|"Hợp lệ"| DET["DuplicateDetector sẵn sàng"]
        FP -->|"Sai lệch / thiếu tệp"| FAIL["Fail-fast (dừng khởi động)"]
    end

    subgraph Request["Luồng POST /api/v1/check-pair"]
        UI["Streamlit (app/demo.py) / HTTP Client"] --> API["FastAPI (api/main.py)"]
        API -->|"Rỗng hoặc threshold ngoài [0, 1]"| ERR["HTTP 422"]
        API --> CLN["TextPreprocessor.clean(q1, q2)"]
        CLN -->|"clean(q1) == clean(q2)"| IDENT["Trả ngay score = 1.0, is_duplicate = (1.0 >= τ)"]
        CLN -->|"Khác chuỗi"| SEG["TextPreprocessor.process (tách từ pyvi)"]
        SEG --> SYM["Đảm bảo đối xứng (canonical_sort / bidirectional_avg)"]
        SYM --> ENC["PhoBERT Cross-Encoder (max_length = 256, longest_first)"]
        ENC --> CAL["Temperature Scaling: logits_to_probs(logits, T)"]
        CAL --> CMP{"score >= ngưỡng τ?"}
        CMP -->|"Có"| DUP["Trùng ý (is_duplicate = true)"]
        CMP -->|"Không"| DIFF["Khác ý (is_duplicate = false)"]
    end
```

### Chi tiết từng bước trong luồng suy luận

1. **Khởi động & Ràng buộc toàn vẹn (`lifespan`):**
   - `FastAPI` nạp cấu hình từ `VIQP_CROSS_ENCODER_CONFIG` (mặc định `configs/cross_encoder_config.yaml`) và thư mục checkpoint từ `VIQP_CROSS_ENCODER` (mặc định `artifacts/cross_encoder/best`).
   - `PhoBERTCrossEncoder.load` đọc `metadata.json`, đối chiếu `artifact_version = 1`, `max_length`, `truncation`, `symmetry_mode`, `segmenter`, `preprocess_config`, rồi tính lại **SHA-256 `fingerprint`** từ tệp trọng số (`model.safetensors`/`pytorch_model.bin`), `config.json`, các tệp tokenizer và đầu ra mẫu của `TextPreprocessor`. Nếu có bất kỳ sai lệch nào, hệ thống dừng ngay lập tức (*fail-fast*).
2. **Xác thực & Làm sạch đầu vào:**
   - `CheckPairRequest` từ chối chuỗi rỗng hoặc chỉ gồm khoảng trắng/ký tự vô hình (`HTTP 422`).
   - `DuplicateDetector.check_pair` gọi `TextPreprocessor.clean` (chuẩn hóa `NFC`, xóa ký tự vô hình `\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u00ad`, gộp khoảng trắng thừa; giữ nguyên dấu tiếng Việt và chữ hoa/thường).
   - Nếu hai câu trùng khớp sau `clean` (hoặc sau `process`), hệ thống trả ngay `similarity_score = 1.0` mà không cần chạy mô hình.
3. **Đóng gói cặp, Tính đối xứng & Chấm điểm:**
   - Hai câu được tách từ bằng `pyvi` qua `TextPreprocessor.process`.
   - Để đảm bảo tính chất `f(A, B) == f(B, A)`:
     - Chế độ `canonical_sort` *(mặc định)*: sắp xếp cặp chuỗi đã xử lý theo thứ tự từ điển `(a, b) if a <= b else (b, a)` rồi suy luận 1 lượt duy nhất (tối ưu độ trễ).
     - Chế độ `bidirectional_avg`: suy luận cả 2 chiều `[(a, b), (b, a)]` trong cùng batch rồi lấy trung bình xác suất sau hiệu chỉnh.
   - Tokenizer đóng gói cả cặp vào cùng một chuỗi token của `vinai/phobert-base-v2` với `max_length = 256` và `truncation = "longest_first"` để hai câu tương tác trực tiếp qua cross-attention và không cắt cụt hoàn toàn vế thứ hai.
4. **Hiệu chỉnh xác suất & Ra quyết định:**
   - Logits đầu ra `(N, 2)` được chia cho tham số nhiệt độ `T` (**Temperature Scaling**) trước khi tính softmax để phân phối xác suất mượt và ổn định hơn.
   - Điểm `similarity_score` được so sánh với `threshold` truyền trong request (nếu có) hoặc `threshold` mặc định lưu trong `metadata.json` (`0.8426` ở checkpoint hiện tại).

---

## 3. Chi tiết các Thành phần Mã nguồn

| Thành phần | Tệp nguồn | Trách nhiệm chính |
| :--- | :--- | :--- |
| **Cấu hình & Kiểm định** | [src/config.py](src/config.py), [cross_encoder_config.yaml](configs/cross_encoder_config.yaml) | Định nghĩa `CrossEncoderAppConfig` (`seed`, `preprocessing`, `model`, `data`, `training`, `evaluation`, `serving`) và kiểm tra ràng buộc hợp lệ khi nạp YAML |
| **Tiền xử lý thống nhất** | [src/preprocessing.py](src/preprocessing.py) | Cung cấp `TextPreprocessor` (`clean`, `process`, `process_batch`, `segmenter_name`) dùng chung giữa huấn luyện và phục vụ |
| **Cross-Encoder & Fingerprint** | [src/cross_encoder.py](src/cross_encoder.py) | Cài đặt `PhoBERTCrossEncoder`, `logits_to_probs`, `fit_temperature`, `compute_cross_encoder_fingerprint`, `save_artifacts`, `load` |
| **Điều phối suy luận** | [src/inference.py](src/inference.py) | Cài đặt `DuplicateDetector.from_config` và `DuplicateDetector.check_pair` trả `PairCheckResult` |
| **REST API** | [api/main.py](api/main.py), [api/schemas.py](api/schemas.py) | Cung cấp `create_app`, endpoint `GET /health` và `POST /api/v1/check-pair`, đo `latency_ms` |
| **HTTP Client & Demo UI** | [app/client.py](app/client.py), [app/demo.py](app/demo.py) | `DetectorApiClient` (dùng `httpx`) và giao diện `Streamlit` nhập 2 câu, thanh trượt ngưỡng $\tau$, hiển thị điểm & kết luận |

### Cấu trúc Artifact Checkpoint hiện tại

Thư mục [artifacts/cross_encoder/best](artifacts/cross_encoder/best) chứa trọng số (`model.safetensors`), cấu hình (`config.json`), tokenizer (`vocab.txt`, `bpe.codes`, `tokenizer_config.json`, `added_tokens.json`) và [metadata.json](artifacts/cross_encoder/best/metadata.json) với các tham số đang hoạt động:

- `model_name`: `vinai/phobert-base-v2`
- `stage`: `1` (checkpoint văn phong chuẩn)
- `max_length`: `256`, `truncation`: `longest_first`, `symmetry_mode`: `canonical_sort`
- `segmenter`: `pyvi` (`use_word_segmentation = true`, `lowercase = false`, `prefix = ""`)
- `temperature`: `2.0109310205867534`, `threshold`: `0.8425540924072266`

---

## 4. Quy tắc Ngữ nghĩa trên Văn phong Chuẩn

Hệ thống phân loại **1 (Trùng ý)** khi hai câu cùng ý định và giữ nguyên các ràng buộc ngữ nghĩa, và **0 (Khác ý)** khi khác đối tượng, điều kiện, phủ định, số lượng hoặc mốc thời gian:

| Câu 1 | Câu 2 | Nhãn mong đợi | Điểm cần nắm |
| :--- | :--- | :---: | :--- |
| `Chưa đóng học phí thì có được đăng ký môn học không?` | `Nếu chưa nộp học phí thì tôi có thể đăng ký môn học không?` | `1` | Diễn đạt khác nhưng giữ nguyên điều kiện *"chưa đóng/nộp"*. |
| `Chưa đóng học phí thì có được đăng ký môn học không?` | `Đã đóng học phí thì có được đăng ký môn học không?` | `0` | Một từ làm đảo hoàn toàn điều kiện đăng ký. |
| `Tôi có thể đổi mật khẩu tài khoản ở đâu?` | `Hướng dẫn cách thay đổi mật khẩu tài khoản?` | `1` | Cùng mục đích hỏi nơi/cách đổi mật khẩu. |
| `Máy tính HP còn thời hạn bảo hành không?` | `Máy tính HP còn được áp dụng đổi trả không?` | `0` | *Bảo hành* và *đổi trả* là hai chính sách khác nhau. |
| `Thư viện mở cửa lúc mấy giờ?` | `Thư viện đóng cửa lúc mấy giờ?` | `0` | Cùng chủ đề thư viện nhưng hỏi hai mốc giờ đối lập. |

---

## 5. Quy trình Huấn luyện Offline (Văn phong Chuẩn)

Checkpoint nạp vào [artifacts/cross_encoder/best](artifacts/cross_encoder/best) được xây dựng theo quy trình huấn luyện văn phong chuẩn (tách biệt khỏi runtime phục vụ API):

1. **Chốt tiền xử lý cố định:** Khóa pipeline làm sạch nhẹ và bộ tách từ `pyvi` (`use_word_segmentation: true`, `lowercase: false`).
2. **Fine-tune trên dữ liệu chuẩn:** Fine-tune toàn bộ `vinai/phobert-base-v2` (cross-encoder nhị phân) trên **ViePAWS** (`sentence1`, `sentence2`, `label`), có thể bổ trợ câu hỏi chuẩn từ **ViQP** (`viqp_train_max_pairs`). Khi huấn luyện, augment cả hai chiều `(A, B)` và `(B, A)` (`bidirectional_augment: true`) để học tính đối xứng.
3. **Hiệu chỉnh & khóa ngưỡng:** Fit `temperature` bằng Temperature Scaling trên `dev`, chọn ngưỡng tối đa hóa F1 trên `dev` (hòa F1 ưu tiên ngưỡng cao hơn) và kiểm tra trên các cặp bẫy phủ định, thời gian, số lượng, điều kiện trước khi đóng gói `metadata.json`.

*Định hướng mở rộng sau (ngoài phạm vi hiện tại):* Sau khi ổn định hoàn toàn phiên bản văn phong chuẩn, có thể mở rộng sang pha xử lý teencode, viết tắt và câu không dấu bằng fine-tune bổ sung có kiểm soát (kết hợp mẫu âm khó phong cách chat và augment bỏ dấu, giữ tập test chuẩn làm hàng rào chống hồi quy).

---

## 6. Vận hành và Kiểm thử Cục bộ

Chạy từ thư mục gốc `e:\NLP-4\` sau khi kích hoạt `.venv`:

```powershell
# Khởi chạy FastAPI backend (mặc định nạp configs/cross_encoder_config.yaml & artifacts/cross_encoder/best)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Ở terminal khác, khởi chạy giao diện Streamlit Demo
streamlit run app/demo.py --server.port 8501

# Chạy bộ kiểm thử offline và kiểm tra lint/format
pytest tests/ -v -m "not slow"
ruff check src api app tests
ruff format --check src api app tests
```

Chi tiết ràng buộc kỹ thuật, hợp đồng schema và tiêu chí nghiệm thu xem tại [SPEC.md](SPEC.md).
