# Spec: Hệ thống Phát hiện Câu hỏi Trùng lặp Tiếng Việt (Sentence-BERT + `SCM-LAB/ViQP`)

> **Trạng thái:** Approved — Đã xác nhận các quyết định thiết kế; sẵn sàng lập kế hoạch (`tasks/plan.md`) và triển khai.
> **Nguồn tham chiếu:** [DE_XUAT_HE_THONG_SBERT_VIQP.md](DE_XUAT_HE_THONG_SBERT_VIQP.md)
> **Môi trường phát hiện:** Windows, Python `3.12.10`, GPU `NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM, CUDA 13.1)`.

---

## 1. Objective

Xây dựng hệ thống end-to-end **Phát hiện câu hỏi trùng lặp Tiếng Việt (Duplicate Question Detection)** dựa trên **Sentence-BERT (Bi-Encoder)** huấn luyện/tinh chỉnh trên bộ dữ liệu Hugging Face **`SCM-LAB/ViQP`** (~56.1k cặp câu hỏi paraphrase tiếng Việt).

### Phạm vi chức năng (User Stories)
1. **Chuẩn bị dữ liệu chống rò rỉ (Leakage-free Dataset Pipeline):** Tải `SCM-LAB/ViQP`, chuẩn hóa tiếng Việt (Unicode NFC + tách từ có điều kiện theo backbone), gom cụm câu hỏi đồng nghĩa bằng đồ thị (*Connected Components*), chia `train` / `val` / `test` theo cụm, và sinh mẫu âm tính (**Random + Hard Negative Mining bằng BM25**).
2. **Huấn luyện & Đánh giá Sentence-BERT:**
   * Đánh giá baseline zero-shot trước khi fine-tune.
   * Fine-tune Bi-Encoder (`bkai-foundation-models/vietnamese-bi-encoder`) với `CachedMultipleNegativesRankingLoss` tối ưu cho GPU **6 GB VRAM**.
   * Đánh giá trên 2 bộ chỉ số: **Phân loại cặp** (F1, Precision, Recall, PR-AUC, ROC-AUC, tối ưu ngưỡng $\tau^*$ trên `val`) và **Truy xuất** (Recall@1/5/10, MRR@10).
3. **Đánh chỉ mục & Suy luận thời gian thực (Vector Search + API):**
   * Đánh chỉ mục toàn bộ kho câu hỏi bằng **FAISS** (Inner Product trên vector đã chuẩn hóa L2).
   * Cung cấp REST API (`FastAPI`) hỗ trợ kiểm tra cặp câu hỏi (`check-pair`), tìm câu hỏi trùng lặp (`search-duplicates`), và thêm câu hỏi mới (`index/add`).
   * Cung cấp giao diện thử nghiệm (Demo UI) trực quan cho người dùng kiểm thử.

### Ngoài phạm vi v1 (Out of Scope cho bản đầu tiên — có thể mở rộng ở v2)
* Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`) — thiết kế sẵn điểm mở rộng (interface), mặc định tắt ở v1 để ưu tiên tốc độ và giới hạn 6 GB VRAM.
* Triển khai Vector DB phân tán (`Qdrant` / `Milvus`) và Docker/Kubernetes production.
* Xuất mô hình sang `ONNX Runtime` lượng tử hóa INT8 (để ở giai đoạn tối ưu sau khi đạt chuẩn chất lượng).

---

## 2. Tech Stack

| Thành phần | Công nghệ & Phiên bản mục tiêu | Ghi chú |
| :--- | :--- | :--- |
| **Ngôn ngữ & Môi trường** | Python `3.12.10` + `.venv` cục bộ | Tách biệt hoàn toàn khỏi global Python |
| **Deep Learning** | `torch>=2.4` (CUDA wheel), `accelerate>=0.34` | Tận dụng `bf16`/`fp16` trên RTX 4050 (6 GB VRAM) |
| **SBERT & NLP** | `sentence-transformers>=3.2`, `transformers>=4.45`, `datasets>=3.0` | Dùng `SentenceTransformerTrainer` + `BatchSamplers.NO_DUPLICATES` |
| **Backbone chính** | `bkai-foundation-models/vietnamese-bi-encoder` | PhoBERT-base-v2 (768-dim), **bắt buộc tách từ** |
| **Backbone đối chứng** | `intfloat/multilingual-e5-base` (tùy chọn) | Không cần tách từ, thêm prefix `query: ` |
| **Tách từ Tiếng Việt** | `pyvi` *(fallback: `underthesea` nếu lỗi wheel trên Win/Py3.12)* | Chuẩn hóa Unicode `NFC` trước khi tách từ |
| **Mining & Đánh giá** | `rank-bm25>=0.2.2`, `networkx>=3.3`, `scikit-learn>=1.5`, `numpy>=1.26`, `pandas>=2.2` | Connected Components + BM25 Hard Negatives |
| **Vector Search** | `faiss-cpu>=1.8` | `IndexFlatIP` trên vector chuẩn hóa L2 |
| **API & Demo** | `fastapi>=0.115`, `uvicorn>=0.32`, `pydantic>=2.9`, `streamlit>=1.39` *(hoặc Gradio)* | REST API + Demo UI |
| **Config & Quality** | `pyyaml>=6.0`, `pytest>=8.3`, `pytest-cov>=5.0`, `httpx>=0.27`, `ruff>=0.7` | Test, coverage và lint |

---

## 3. Commands

Tất cả lệnh chạy từ thư mục gốc `d:\Hudatini\NLP` trong PowerShell sau khi kích hoạt `.venv`:

```powershell
# 1. Khởi tạo môi trường ảo & cài đặt thư viện
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Kiểm tra chất lượng mã nguồn (Lint & Format)
ruff check src api app tests
ruff format --check src api app tests

# 3. Chạy toàn bộ kiểm thử tự động & đo độ phủ
pytest tests/ -v --cov=src --cov=api --cov-report=term-missing

# 4. Chạy pipeline dữ liệu (EDA + Tiền xử lý + Tạo Hard Negatives)
python -m src.eda --output-dir reports/eda
python -m src.dataset_builder --config configs/train_config.yaml

# 5. Đánh giá Zero-shot Baseline (trước khi fine-tune)
python -m src.evaluate --config configs/train_config.yaml --mode zero-shot

# 6. Huấn luyện (Fine-tune) Sentence-BERT
python -m src.train_sbert --config configs/train_config.yaml

# 7. Đánh giá chính thức (tìm ngưỡng τ* trên val, đánh giá trên test)
python -m src.evaluate --config configs/train_config.yaml --mode trained

# 8. Đánh chỉ mục FAISS từ kho câu hỏi
python -m src.indexer --config configs/train_config.yaml

# 9. Khởi chạy API & Demo UI
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
streamlit run app/demo.py --server.port 8501
```

---

## 4. Project Structure

```text
d:\Hudatini\NLP\
├── SPEC.md                         # Đặc tả kỹ thuật chính thức (nguồn chân lý)
├── DE_XUAT_HE_THONG_SBERT_VIQP.md  # Tài liệu đề xuất kiến trúc ban đầu
├── tasks/
│   ├── plan.md                     # Kế hoạch triển khai theo giai đoạn (Phase 2)
│   └── todo.md                     # Danh sách task chi tiết kèm trạng thái (Phase 3)
├── configs/
│   └── train_config.yaml           # Toàn bộ cấu hình mô hình, dữ liệu, ngưỡng, đường dẫn
├── data/                           # (Git-ignored) Dữ liệu thô & đã xử lý
│   ├── raw/                        # Cache SCM-LAB/ViQP
│   └── processed/                  # train_triplets.parquet, val_pairs.parquet, test_pairs.parquet, corpus.parquet
├── artifacts/                      # (Git-ignored) Model checkpoints, FAISS index, threshold.json
├── reports/                        # Báo cáo EDA, kết quả đánh giá JSON/Markdown
├── src/
│   ├── __init__.py
│   ├── config.py                   # Dataclass/Pydantic loader & validator cho train_config.yaml
│   ├── preprocessing.py            # Chuẩn hóa Unicode NFC, làm sạch văn bản, tách từ có điều kiện
│   ├── eda.py                      # Thống kê bộ SCM-LAB/ViQP (số dòng, độ dài, rò rỉ train/test)
│   ├── dataset_builder.py          # Connected Components, Group Split, BM25 Hard Negative Mining
│   ├── train_sbert.py              # Fine-tune Sentence-BERT (CachedMNRL, early stopping, logging)
│   ├── evaluate.py                 # BinaryClassification + Retrieval metrics + tối ưu ngưỡng τ*
│   ├── indexer.py                  # Encode câu hỏi L2-norm + lưu/tải FAISS IndexFlatIP & metadata
│   └── inference.py                # DuplicateDetector (check_pair, search_duplicates, add_question)
├── api/
│   ├── __init__.py
│   ├── schemas.py                  # Pydantic request/response models
│   └── main.py                     # FastAPI endpoints (/health, /api/v1/check-pair, /search-duplicates, /index/add)
├── app/
│   └── demo.py                     # Giao diện demo tương tác
├── tests/
│   ├── conftest.py                 # Shared fixtures & FakeEncoder (nhanh, deterministic, không cần GPU)
│   ├── test_config.py
│   ├── test_preprocessing.py
│   ├── test_dataset_builder.py
│   ├── test_evaluate.py
│   ├── test_indexer.py
│   ├── test_inference.py
│   └── test_api.py
├── requirements.txt
├── pyproject.toml                  # Cấu hình ruff & pytest
└── .gitignore
```

---

## 5. Code Style

### Quy ước chung
* **Định dạng & Lint:** Tuân thủ `ruff` (độ dài dòng tối đa `100` ký tự, sắp xếp import chuẩn `isort`).
* **Kiểu dữ liệu (Type Hints):** Bắt buộc khai báo type hints đầy đủ cho mọi hàm public, phương thức và trường dữ liệu (`from __future__ import annotations`).
* **Tính tất định (Determinism):** Mọi thao tác ngẫu nhiên (split, sampling, training) phải nhận `seed: int` rõ ràng.
* **Train-Serve Consistency:** Cả training và inference đều **bắt buộc** gọi chung một hàm `TextPreprocessor.process(text)` từ `src/preprocessing.py`, không lặp lại logic tiền xử lý ở nơi khác.
* **Đặt tên:** `snake_case` cho hàm/biến/file, `PascalCase` cho class/Pydantic model, `UPPER_SNAKE_CASE` cho hằng số.

### Ví dụ mẫu chuẩn (`src/preprocessing.py`)

```python
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

_MULTISPACE_RE = re.compile(r"\s+")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


@dataclass(frozen=True)
class PreprocessConfig:
    """Cấu hình tiền xử lý đồng nhất giữa training và inference."""

    use_word_segmentation: bool = True
    lowercase: bool = False
    prefix: str = ""


class TextPreprocessor:
    """Chuẩn hóa văn bản tiếng Việt và tách từ có điều kiện theo backbone."""

    def __init__(
        self,
        config: PreprocessConfig,
        tokenizer_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.config = config
        self._tokenizer_fn = tokenizer_fn

    def clean(self, text: str) -> str:
        normalized = unicodedata.normalize("NFC", text)
        cleaned = _INVISIBLE_CHARS_RE.sub("", normalized)
        cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
        if self.config.lowercase:
            cleaned = cleaned.lower()
        return cleaned

    def process(self, text: str) -> str:
        cleaned = self.clean(text)
        if not cleaned:
            return ""
        if self.config.use_word_segmentation and self._tokenizer_fn is not None:
            cleaned = self._tokenizer_fn(cleaned)
        if self.config.prefix:
            return f"{self.config.prefix}{cleaned}"
        return cleaned
```

---

## 6. Testing Strategy

### Framework & Cấu trúc
* **Framework:** `pytest` + `pytest-cov` + `fastapi.testclient.TestClient` (`httpx`).
* **Vị trí:** Tất cả kiểm thử nằm trong `tests/`, đặt tên `test_<module>.py`.
* **Mục tiêu độ phủ (Coverage):** $\ge$ **85%** cho các module logic lõi (`preprocessing.py`, `dataset_builder.py`, `evaluate.py`, `indexer.py`, `inference.py`, `api/`).

### Phân tầng kiểm thử (Test Pyramid)

| Tầng | Tỷ trọng | Phạm vi & Yêu cầu | Tốc độ |
| :--- | :---: | :--- | :--- |
| **Unit Tests (Small)** | ~75% | Test logic thuần trên dữ liệu nhỏ tổng hợp: chuẩn hóa NFC/NFD, tách từ bật/tắt, Connected Components không leakage, BM25 hard negative không nằm cùng cụm, chọn ngưỡng $\tau^*$ tối ưu F1, tính Recall@K & MRR@10. **Không gọi mạng, không tải model Hugging Face.** | < 2 giây |
| **Integration Tests (Medium)** | ~20% | Test `FaissIndexer` + `DuplicateDetector` dùng **`FakeEncoder`** (encoder xác định, vector 16 chiều chuẩn hóa L2) để kiểm tra lưu/tải index, tìm kiếm Top-K, thêm câu hỏi mới; test toàn bộ endpoint FastAPI qua `TestClient` (bao gồm input rỗng, lỗi validation 422). | < 5 giây |
| **Smoke / E2E Test (Large — đánh dấu `@pytest.mark.slow`)** | ~5% | Kiểm tra tải mẫu nhỏ từ `SCM-LAB/ViQP` và chạy encode thật bằng model pretrained (chạy thủ công khi có mạng/GPU, không chặn unit suite mặc định). | 10–60 giây |

### Quy tắc viết test
* Tuân thủ chặt **TDD (RED $\rightarrow$ GREEN $\rightarrow$ REFACTOR)** cho mọi module hành vi mới.
* Dùng **Fake / Real implementation** (`FaissIndexer` thật trên `FakeEncoder`) thay vì mock nội bộ các hàm của FAISS hoặc scikit-learn.
* Kiểm thử đầy đủ các trường hợp biên: chuỗi rỗng/chỉ có khoảng trắng, Unicode NFD vs NFC tiếng Việt, đồ thị có chu trình/bắc cầu 3+ câu, index rỗng khi truy vấn, `top_k` lớn hơn số lượng câu trong index.

---

## 7. Boundaries

### Always Do (Luôn thực hiện)
* Khởi tạo Git repo và tạo commit nhỏ, mô tả rõ ràng sau mỗi increment đã xanh test.
* Viết test thất bại (RED) trước khi viết code triển khai (GREEN) cho từng task.
* Chạy `pytest tests/ -v -m "not slow"` và `ruff check` sau mỗi thay đổi code.
* Kiểm tra và ngăn chặn rò rỉ dữ liệu (zero overlap giữa tập `train`, `val`, `test` ở cấp độ câu hỏi đã chuẩn hóa).
* Tìm ngưỡng quyết định $\tau^*$ **duy nhất trên tập `val`** và khóa cứng khi đánh giá trên `test`.
* Quản lý VRAM an toàn cho RTX 4050 6 GB (`bf16`/`fp16`, `CachedMultipleNegativesRankingLoss`, `max_seq_length=128`).

### Ask First (Hỏi xác nhận trước)
* Thay đổi mô hình backbone chính (ví dụ chuyển sang `BAAI/bge-m3` nặng hơn hoặc thêm Cross-Encoder Reranker vào v1).
* Thêm phụ thuộc nặng mới (như Docker/Qdrant server, Java runtime cho `VnCoreNLP`).
* Chạy các lệnh tải model lớn hoặc huấn luyện kéo dài nhiều phút/giờ trên GPU.
* Thay đổi hợp đồng API (`api/schemas.py`) hoặc định dạng dữ liệu đầu ra sau khi đã thống nhất.

### Never Do (Tuyệt đối không làm)
* Không bao giờ chọn ngưỡng $\tau^*$ hoặc tinh chỉnh siêu tham số dựa trên tập `test`.
* Không commit file dữ liệu lớn (`data/`), model weights (`artifacts/`), file index nhị phân, hay secrets/API tokens (`.env`, Hugging Face token) lên Git.
* Không dùng logic tiền xử lý khác nhau giữa lúc train và lúc suy luận API.
* Không xóa hoặc skip (`@pytest.mark.skip`) các test đang fail để ép build xanh.
* Không chỉnh sửa thư mục `.agents/` khi không được yêu cầu.

---

## 8. Success Criteria

Hệ thống được coi là hoàn thành (Done) khi **tất cả** các tiêu chí sau được kiểm chứng bằng số liệu thực tế:

1. **Dữ liệu sạch & Không rò rỉ:**
   * `0` câu hỏi (sau chuẩn hóa) bị trùng chéo giữa `train_sub`, `val`, và `test`.
   * `0` mẫu negative (cả Random lẫn BM25 Hard Negative) thuộc cùng Connected Component với câu hỏi gốc.
   * Có báo cáo EDA lưu tại `reports/eda/` ghi nhận rõ tên cột thực tế, số lượng mẫu, độ dài token và tỷ lệ trùng lặp của `SCM-LAB/ViQP`.
2. **Chất lượng mô hình (đo trên tập `test` với ngưỡng $\tau^*$ chọn từ `val`):**
   * Mô hình fine-tuned **vượt trội rõ rệt so với baseline zero-shot** trên cả **F1-Score** (tối thiểu `+0.05` F1 tuyệt đối hoặc đạt `F1 >= 0.85` trên tập test cân bằng có 50% Hard Negatives) và **MRR@10** / **Recall@5**.
   * Báo cáo đánh giá kèm phân tích lỗi (ví dụ False Positive / False Negative tiêu biểu) được xuất ra `reports/evaluation_report.md`.
3. **Hiệu năng suy luận & Đánh chỉ mục:**
   * Đánh chỉ mục thành công toàn bộ kho câu hỏi `ViQP` vào FAISS (`IndexFlatIP`).
   * Độ trễ truy vấn đơn lẻ `POST /api/v1/search-duplicates` (bao gồm tiền xử lý + encode 1 câu + tìm FAISS Top-10) đạt **`< 50 ms`** trên GPU (hoặc `< 150 ms` trên CPU).
4. **Kiểm thử & Chất lượng mã nguồn:**
   * Toàn bộ unit + integration test pass (`pytest tests/ -m "not slow"` exit code `0`), độ phủ code lõi $\ge$ 85%.
   * `ruff check` báo `0` lỗi.
   * API FastAPI và Demo UI khởi chạy trơn tru, xử lý đúng đầu vào tiếng Việt có dấu, lỗi chính tả khoảng trắng và đầu vào không hợp lệ.

---

## 9. Confirmed Decisions

Các quyết định đã được chốt cho bản v1:
1. **Giao diện Demo:** **Streamlit** kết nối trực tiếp tới FastAPI backend.
2. **Kiến trúc mô hình v1:** **Stage 1 (Bi-Encoder + FAISS)**, thiết kế sẵn interface mở rộng (`RerankerProtocol`) để dễ tích hợp Stage 2 Cross-Encoder ở v2.
3. **Môi trường huấn luyện:** Huấn luyện trực tiếp trên **NVIDIA RTX 4050 Laptop (6 GB VRAM)** cục bộ với `bf16`, `max_seq_length=128`, `CachedMultipleNegativesRankingLoss` (`mini_batch_size=16`, `batch_size=64`).
4. **Quản lý phiên bản:** Khởi tạo Git repo (`git init`) tại `d:\Hudatini\NLP` và commit từng increment theo quy trình TDD.
