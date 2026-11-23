# Đề xuất Công nghệ, Kiến trúc và Quy trình Xử lý
## Hệ thống Phát hiện Câu hỏi Trùng lặp Tiếng Việt sử dụng Sentence-BERT (Dataset: `SCM-LAB/ViQP`)

---

## 1. Tổng quan bài toán & Phân tích dữ liệu `SCM-LAB/ViQP`

### 1.1. Mục tiêu bài toán
Xây dựng hệ thống **Phát hiện câu hỏi trùng lặp (Duplicate Question Detection)** cho tiếng Việt có khả năng:
1. **So khớp theo cặp (Pairwise Verification):** Xác định hai câu hỏi bất kỳ $(q_1, q_2)$ có mang cùng ý định/ngữ nghĩa hay không.
2. **Truy xuất & Gom nhóm trùng lặp (Semantic Search / Deduplication):** Với một câu hỏi mới từ người dùng, tìm nhanh Top-K câu hỏi tương đồng nhất trong cơ sở dữ liệu hàng chục/hàng trăm nghìn câu hỏi với độ trễ thấp (dưới 50ms).

### 1.2. Đặc điểm & Thách thức của bộ dữ liệu `SCM-LAB/ViQP`
* **Quy mô:** Khoảng **56.100 dòng** dữ liệu tiếng Việt, được chia sẵn thành 2 tập:
  * `train`: ~34.500 cặp câu hỏi.
  * `test`: ~21.600 cặp câu hỏi.
* **Bản chất dữ liệu (Điểm cốt lõi cần lưu ý):** `SCM-LAB/ViQP` (Vietnamese Question Paraphrasing) ban đầu được thiết kế cho bài toán **tạo câu hỏi diễn giải (Paraphrase Generation)**. Do đó, các dòng dữ liệu gốc chủ yếu là **các cặp dương tính (Positive Pairs)** — gồm một câu hỏi gốc và câu hỏi viết lại tương đương nghĩa, **không có sẵn nhãn âm tính (Non-duplicate / Label = 0)** như bộ Quora Question Pairs (QQP).
* **Hệ quả kỹ thuật:**
  1. Cần có chiến lược **sinh mẫu âm tính (Negative Sampling & Hard Negative Mining)** bài bản để mô hình phân biệt được các câu hỏi *trùng từ khóa nhưng khác ý nghĩa*.
  2. Cần kiểm tra **rò rỉ dữ liệu (Data Leakage)** và hiện tượng **bắc cầu (Transitivity)** (ví dụ: nếu A trùng B và B trùng C thì A và C cũng là trùng lặp, không được chọn C làm mẫu âm tính của A).

---

## 2. Đề xuất Công nghệ (Tech Stack)

### 2.1. Mô hình Bi-Encoder (Sentence-BERT Backbone)

| Mô hình | Backbone / Nguồn | Kích thước Vector | Yêu cầu tách từ tiếng Việt | Đánh giá & Khuyến nghị |
| :--- | :--- | :---: | :---: | :--- |
| **`bkai-foundation-models/vietnamese-bi-encoder`** *(Khuyên dùng chính)* | PhoBERT-base-v2 (BKAI) | 768 | **Có** (`pyvi` / `vncorenlp`) | Đã được pre-train chuyên sâu cho truy xuất ngữ nghĩa tiếng Việt (MSMARCO, SQuAD, Zalo Legal). Hội tụ nhanh và đạt độ chính xác rất cao khi fine-tune trên ViQP. |
| **`vinai/phobert-base-v2`** | RoBERTa tiếng Việt (VinAI) | 768 | **Có** (`pyvi` / `vncorenlp`) | Backbone tiếng Việt chuẩn mực; phù hợp để huấn luyện SBERT từ đầu (thêm lớp Mean Pooling) làm mốc so sánh (baseline). |
| **`keepitreal/vietnamese-sbert`** | PhoBERT (Community) | 768 | **Có** | Mô hình SBERT tiếng Việt đời đầu; thích hợp làm baseline để đối chứng hiệu năng. |
| **`intfloat/multilingual-e5-base`** | XLM-RoBERTa | 768 | **Không** (dùng prefix `query:`) | Hỗ trợ tốt câu hỏi pha trộn tiếng Việt – tiếng Anh (code-switching, thuật ngữ IT/chuyên ngành), không phụ thuộc bộ tách từ. |
| **`BAAI/bge-m3`** | XLM-RoBERTa-large | 1024 | **Không** | Hỗ trợ đồng thời Dense + Sparse (Lexical) + Multi-vector; độ chính xác top đầu nhưng nặng hơn về VRAM và tốc độ suy luận. |

> **Khuyến nghị triển khai:** Sử dụng **`bkai-foundation-models/vietnamese-bi-encoder`** làm mô hình chính cho tiếng Việt thuần, và đối chứng với **`intfloat/multilingual-e5-base`** (hoặc **`BAAI/bge-m3`**) nếu tập câu hỏi có nhiều từ mượn/thuật ngữ tiếng Anh.

### 2.2. Mô hình Cross-Encoder Reranker (Tùy chọn cho độ chính xác cao)
* **`BAAI/bge-reranker-v2-m3`** hoặc **Cross-Encoder fine-tune từ `vinai/phobert-base-v2`**: Dùng ở bước thứ 2 để chấm điểm lại Top-K ứng viên do Bi-Encoder trả về, giúp giảm mạnh tỷ lệ dương tính giả (False Positive).

### 2.3. Hệ sinh thái Thư viện & Hạ tầng

| Hạng mục | Công nghệ đề xuất | Vai trò |
| :--- | :--- | :--- |
| **Xử lý dữ liệu & NLP tiếng Việt** | `datasets` (Hugging Face), `pandas`, `pyvi` (hoặc `py_vncorenlp`), `unicodedata` | Tải `SCM-LAB/ViQP`, chuẩn hóa Unicode NFC, tách từ tiếng Việt (word segmentation), lọc nhiễu. |
| **Huấn luyện SBERT** | `PyTorch`, `sentence-transformers` ($\ge$ v3.x), `transformers`, `accelerate` | Fine-tune Bi-Encoder với `SentenceTransformerTrainer`, hỗ trợ Mixed Precision (`fp16`/`bf16`). |
| **Mining & Đánh giá** | `rank-bm25`, `scikit-learn`, `numpy`, `networkx` | Tìm Hard Negatives bằng BM25, gom cụm Connected Components bằng đồ thị, tính F1/ROC-AUC/MRR. |
| **Vector Search / Indexing** | **FAISS** (nghiên cứu / quy mô < 1M câu) hoặc **Qdrant** (production) | Lưu trữ vector và tìm kiếm láng giềng gần nhất (ANN Search - Cosine Similarity / Inner Product). |
| **Tối ưu suy luận** | `ONNX Runtime` / `OpenVINO` (CPU) hoặc `TensorRT` / `FP16` (GPU) | Tăng tốc độ encode câu hỏi gấp 2–4 lần khi triển khai thực tế. |
| **Serving & Demo UI** | `FastAPI` + `Uvicorn`, `Streamlit` hoặc `Gradio` | Cung cấp REST API kiểm tra trùng lặp và giao diện demo trực quan. |
| **Theo dõi thực nghiệm** | `MLflow` hoặc `Weights & Biases (W&B)` | Lưu log loss, siêu tham số, biểu đồ Precision-Recall và quản lý checkpoint mô hình. |

---

## 3. Đề xuất Kiến trúc Hệ thống (System Architecture)

### 3.1. Kiến trúc tổng thể (2-Stage Retrieve & Rerank)

Hệ thống được tách làm **2 luồng độc lập**: luồng **Offline** (huấn luyện mô hình & đánh chỉ mục vector) và luồng **Online** (xử lý truy vấn thời gian thực).

```mermaid
flowchart TD
    subgraph OFFLINE["1. Luồng Offline (Huấn luyện & Đánh chỉ mục)"]
        A["Dataset: SCM-LAB/ViQP"] --> B["Tiền xử lý Tiếng Việt<br/>(Unicode NFC, Làm sạch, Tách từ)"]
        B --> C["Gom cụm Đồ thị (Connected Components)<br/>& Chống Data Leakage"]
        C --> D["Tạo cặp huấn luyện<br/>(Positive + Hard Negatives via BM25/Dense)"]
        D --> E["Fine-tune Sentence-BERT<br/>(MultipleNegativesRankingLoss)"]
        E --> F["Model Checkpoint<br/>(Bi-Encoder + Tối ưu ngưỡng τ)"]
        F --> G["Encode toàn bộ kho câu hỏi"]
        G --> H[("Vector Database<br/>FAISS / Qdrant")]
    end

    subgraph ONLINE["2. Luồng Online (Suy luận thời gian thực)"]
        Q["Câu hỏi mới từ người dùng"] --> P["Tiền xử lý & Tách từ<br/>(Đồng nhất với lúc train)"]
        P --> ENC["Sentence-BERT Bi-Encoder<br/>(L2-Normalized Embedding)"]
        ENC --> ANN["Tìm kiếm Top-K câu hỏi tương đồng<br/>(Cosine Similarity trong FAISS/Qdrant)"]
        H -.-> ANN
        ANN --> RERANK{"Bước 2 (Tùy chọn):<br/>Cross-Encoder Reranker"}
        RERANK --> THR["So sánh với ngưỡng tối ưu τ"]
        THR -->|Score >= τ| DUP["Trùng lặp: Trả về danh sách câu hỏi gốc"]
        THR -->|Score < τ| NEW["Câu hỏi mới: Lưu & cập nhật Vector DB"]
    end
```

### 3.2. Kiến trúc lõi Sentence-BERT (Siamese / Bi-Encoder)

Khác với BERT truyền thống phải ghép cặp `[CLS] Q1 [SEP] Q2 [SEP]` qua toàn bộ 12 tầng Transformer (độ phức tạp $O(N^2)$ khi so sánh $N$ câu hỏi), Sentence-BERT mã hóa từng câu hỏi **độc lập** bằng hai nhánh Transformer chia sẻ trọng số (Siamese Network):

```mermaid
flowchart LR
    Q1["Câu hỏi 1 (đã tách từ)"] --> B1["Backbone Transformer<br/>(VD: PhoBERT-base-v2)"]
    Q2["Câu hỏi 2 (đã tách từ)"] --> B2["Backbone Transformer<br/>(Chia sẻ trọng số)"]
    B1 --> P1["Mean Pooling<br/>+ L2 Normalization"]
    B2 --> P2["Mean Pooling<br/>+ L2 Normalization"]
    P1 --> U["Vector u ∈ R^768"]
    P2 --> V["Vector v ∈ R^768"]
    U --> COS["Cosine Similarity<br/>cos(u, v) = u · v"]
    V --> COS
    COS --> OUT["Độ tương đồng ∈ [-1, 1]"]
```

* **Ưu điểm:** Kho câu hỏi chỉ cần encode **1 lần duy nhất** và lưu vector. Khi có câu hỏi mới, hệ thống chỉ cần chạy Transformer đúng **1 lần** rồi tính tích vô hướng (dot product) trên FAISS trong vài mili-giây.

---

## 4. Quy trình Xử lý Chi tiết (End-to-End Pipeline)

### Giai đoạn 1: Khám phá & Tiền xử lý dữ liệu Tiếng Việt
1. **Khám phá dữ liệu (EDA):**
   * Tải `SCM-LAB/ViQP` bằng `load_dataset("SCM-LAB/ViQP")`, kiểm tra tên cột thực tế, giá trị null/rỗng, phân bố độ dài câu hỏi (token length) để chọn `max_seq_length` hợp lý (thường là `128` hoặc `256` cho câu hỏi).
   * Kiểm tra các cặp trùng lặp hoàn toàn (`q1 == q2`) hoặc đảo ngược (`(q1, q2)` và `(q2, q1)`).
2. **Chuẩn hóa văn bản Tiếng Việt:**
   * **Chuẩn hóa Unicode về dạng dựng sẵn (NFC):** `unicodedata.normalize("NFC", text)`. Rất quan trọng với tiếng Việt để tránh lỗi cùng một chữ nhưng khác mã tổ hợp/dựng sẵn (NFD vs NFC).
   * Chuẩn hóa dấu thanh tiếng Việt kiểu mới/cũ (ví dụ: *hòa* vs *hoà*) nếu cần đồng bộ.
   * Loại bỏ khoảng trắng thừa, ký tự điều khiển ẩn (`\u200b`, `\xa0`), giữ lại dấu câu có ý nghĩa ngữ pháp (dấu `?`, dấu phẩy).
3. **Tách từ Tiếng Việt (Word Segmentation) — Có điều kiện:**
   * **BẮT BUỘC** áp dụng `pyvi.ViTokenizer.tokenize` (hoặc `VnCoreNLP`) nếu dùng mô hình gốc PhoBERT (`bkai-foundation-models/vietnamese-bi-encoder`, `phobert-base-v2`, `vietnamese-sbert`). Ví dụ: `"Làm sao để học tốt?"` $\rightarrow$ `"Làm_sao để học tốt ?"`
   * **KHÔNG** áp dụng tách từ (không thêm dấu `_`) nếu dùng mô hình đa ngôn ngữ (`multilingual-e5-base`, `bge-m3`).

### Giai đoạn 2: Xây dựng tập dữ liệu cho bài toán Phát hiện Trùng lặp
Vì `SCM-LAB/ViQP` chỉ chứa các cặp paraphrase (dương tính), quy trình tạo dữ liệu cần thực hiện theo 3 bước:

1. **Gom cụm đồ thị & Chia tập không rò rỉ (Leakage-free Splitting):**
   * Xem mỗi câu hỏi là một đỉnh, mỗi cặp paraphrase là một cạnh trong đồ thị vô hướng (`networkx`).
   * Tìm các thành phần liên thông (**Connected Components**): mọi câu hỏi trong cùng một cụm được coi là tương đương nghĩa.
   * Chia tập `train` gốc (34.5k) thành **`train_sub` (85–90%)** và **`val` (10–15%)** **theo cụm (group split)**, đồng thời kiểm tra loại bỏ mọi câu hỏi bị trùng chéo với tập `test` (21.6k) để đảm bảo đánh giá khách quan.

2. **Chiến lược tạo mẫu cho Huấn luyện (Training Data):**
   * **Mức 1 (Baseline nhanh & hiệu quả):** Dùng trực tiếp các cặp dương tính `(anchor, positive)` với hàm mất mát **MultipleNegativesRankingLoss (MNRL)**. Trong một batch kích thước $B$, mỗi câu hỏi dương tính tự động sử dụng $B - 1$ câu hỏi khác trong cùng batch (đảm bảo khác cụm) làm mẫu âm tính (*in-batch negatives*).
   * **Mức 2 (Nâng cao — Hard Negative Mining):** Với mỗi câu hỏi `anchor`, sử dụng **BM25** (trùng lặp từ vựng cao) hoặc **Dense Retrieval** (dùng model pretrained `vietnamese-bi-encoder`) để tìm Top-K câu hỏi *giống nhất nhưng KHÔNG thuộc cùng cụm* làm **Hard Negative**. Đưa bộ ba `(anchor, positive, hard_negative)` vào huấn luyện với `MultipleNegativesRankingLoss` (hoặc `CachedMultipleNegativesRankingLoss` để tăng hiệu quả batch size lớn).
   * *Lưu ý lọc False Negative:* Đặt ngưỡng loại trừ (margin/top-k skip, ví dụ chỉ lấy ứng viên từ hạng 5–20 hoặc có score nhỏ hơn ngưỡng an toàn) để hạn chế lấy nhầm câu hỏi thực chất vẫn trùng nghĩa làm negative.

3. **Xây dựng tập Validation & Test chuẩn (Evaluation Benchmark):**
   * Tạo tập đánh giá cặp cân bằng (tỷ lệ Positive : Negative = `1:1` hoặc `1:2`), trong đó tập Negative gồm **50% Random Negatives** (ngẫu nhiên khác cụm) + **50% Hard Negatives** (BM25 score cao nhưng khác cụm). Điều này giúp phản ánh đúng độ khó thực tế thay vì chỉ phân biệt các câu hoàn toàn không liên quan.

### Giai đoạn 3: Huấn luyện & Tinh chỉnh (Fine-tuning) Sentence-BERT

* **Hàm mất mát (Loss Functions) đề xuất:**
  1. **`MultipleNegativesRankingLoss` (Ưu tiên số 1):** Phù hợp nhất với `ViQP` vì tận dụng tối đa cặp dương tính và bộ ba có Hard Negative; tối ưu hóa không gian vector cho cả truy xuất lẫn phân loại.
  2. **`OnlineContrastiveLoss` / `CosineSimilarityLoss` (Phương án bổ sung/đối chứng):** Dùng khi huấn luyện trên tập cặp có nhãn nhị phân `(q1, q2, label ∈ {0, 1})`. `OnlineContrastiveLoss` tập trung tối ưu các cặp khó (hard positives và hard negatives) ngay trong batch.

* **Cấu hình siêu tham số khởi điểm khuyến nghị:**
  * `max_seq_length`: `128` (tăng lên `256` nếu phân bố câu hỏi dài hơn).
  * `batch_size`: `64` đến `128` (với `MNRL`, batch size càng lớn càng nhiều in-batch negatives; có thể dùng `CachedMultipleNegativesRankingLoss` với `mini_batch_size=16` để giả lập batch size 256–512 trên GPU VRAM 12–16GB).
  * `learning_rate`: `2e-5` (AdamW + Linear/Cosine Warmup 10% tổng số bước).
  * `epochs`: `3` đến `5` (kèm Early Stopping theo điểm F1 / AP trên tập Validation).
  * `precision`: `fp16` hoặc `bf16`.
  * `batch_sampler`: `BatchSamplers.NO_DUPLICATES` trong `sentence-transformers` v3 để tránh xuất hiện các câu hỏi trùng lặp trong cùng một batch khi dùng MNRL.

### Giai đoạn 4: Đánh giá & Tối ưu ngưỡng quyết định (Evaluation & Threshold Tuning)

Đánh giá mô hình trên **2 góc độ** để đảm bảo toàn diện:

1. **Đánh giá Phân loại cặp trùng lặp (Pairwise Classification — `BinaryClassificationEvaluator`):**
   * **F1-Score (chỉ số chính)**, Precision, Recall.
   * **PR-AUC (Average Precision)** và **ROC-AUC** (đánh giá chất lượng độc lập với ngưỡng).
   * **Tìm ngưỡng tối ưu ($\tau^*$):** Quét ngưỡng cosine similarity trên tập `Validation` để chọn $\tau^*$ tối đa hóa F1 (hoặc đạt Precision mục tiêu nếu hệ thống yêu cầu hạn chế báo trùng nhầm). **Tuyệt đối không chọn ngưỡng trên tập `Test`**.
2. **Đánh giá Truy xuất trùng lặp (Retrieval — `InformationRetrievalEvaluator`):**
   * **Recall@1, Recall@5, Recall@10:** Tỷ lệ tìm thấy câu hỏi trùng lặp trong Top-K kết quả.
   * **MRR@10 (Mean Reciprocal Rank) & MAP@10:** Đánh giá thứ hạng của câu hỏi trùng lặp đúng.
3. **Phân tích lỗi (Error Analysis):**
   * Kiểm tra các mẫu **False Positive** (giống từ vựng nhưng khác thực thể/ý định, ví dụ: *"Giá iPhone 15 bao nhiêu?"* vs *"Giá iPhone 16 bao nhiêu?"*) và **False Negative** (diễn đạt hoàn toàn khác từ vựng).

### Giai đoạn 5: Triển khai & Tối ưu hiệu năng (Deployment)

1. **Đánh chỉ mục Vector:**
   * Chuẩn hóa L2 tất cả vector embedding, sử dụng `faiss.IndexFlatIP` (chính xác tuyệt đối cho < 100k–500k câu hỏi) hoặc `IndexIVFFlat` / `IndexHNSWFlat` (khi dữ liệu lớn hơn).
2. **Tối ưu tốc độ:**
   * Export Bi-Encoder sang **ONNX (INT8/FP16)** để phục vụ nhanh trên CPU hoặc GPU phổ thông.
3. **Thiết kế API (`FastAPI`):**
   * `POST /api/v1/check-pair`: Nhận `q1, q2` $\rightarrow$ trả về `similarity_score`, `is_duplicate`, `threshold`.
   * `POST /api/v1/search-duplicates`: Nhận `query`, `top_k` $\rightarrow$ trả về danh sách câu hỏi trùng lặp kèm điểm số và trạng thái.
   * `POST /api/v1/index/add`: Thêm câu hỏi mới vào Vector DB.

---

## 5. Cấu trúc Thư mục Dự án Đề xuất

```text
NLP/
├── configs/
│   └── train_config.yaml           # Cấu hình backbone, loss, hyperparams, đường dẫn
├── data/
│   ├── raw/                        # Cache dữ liệu gốc từ SCM-LAB/ViQP
│   └── processed/                  # Dữ liệu đã tách cụm, sinh hard negatives (train/val/test)
├── src/
│   ├── preprocessing.py            # Chuẩn hóa Unicode NFC, làm sạch, tách từ pyvi/vncorenlp
│   ├── dataset_builder.py          # Connected Components, Group Split, BM25/Dense Hard Negative Mining
│   ├── train_sbert.py              # Script fine-tune Sentence-BERT (v3 Trainer)
│   ├── evaluate.py                 # Đánh giá Pairwise (F1, AUC) & Retrieval (MRR, Recall@K), tìm ngưỡng τ
│   ├── indexer.py                  # Encode kho câu hỏi & xây dựng FAISS/Qdrant index
│   └── inference.py                # Pipeline suy luận 2 bước (Bi-Encoder + optional Cross-Encoder)
├── api/
│   └── main.py                     # FastAPI server
├── app/
│   └── demo.py                     # Giao diện demo Streamlit / Gradio
├── notebooks/
│   └── 01_eda_viqp.ipynb           # Phân tích khám phá dữ liệu SCM-LAB/ViQP
├── tests/
│   └── test_pipeline.py            # Unit tests cho tiền xử lý & suy luận
├── requirements.txt
└── README.md
```

---

## 6. Rủi ro Kỹ thuật & Biện pháp Phòng ngừa

| Rủi ro | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| **Bẫy trùng lặp từ khóa (Lexical Overlap Trap)** | Hai câu hỏi giống nhau 90% từ nhưng khác chủ thể/số liệu (VD: *"Hà Nội"* vs *"Đà Nẵng"*). | Bổ sung **Hard Negative Mining bằng BM25** trong lúc train và/hoặc kết hợp **Cross-Encoder Reranker** ở bước 2. |
| **Rò rỉ dữ liệu (Data Leakage)** | Một câu hỏi xuất hiện ở cả `train` và `val`/`test` do tính chất paraphrase nhiều-nhiều. | Gom cụm bằng Connected Components trước khi chia tập; kiểm tra giao giữa tập `train` và `test`. |
| **Lệch tiền xử lý (Train-Serve Skew)** | Lúc train có tách từ (`pyvi`) nhưng lúc deploy quên tách từ hoặc dùng thư viện tách từ khác. | Đóng gói hàm `preprocess()` dùng chung giữa module training và API serving; viết unit test kiểm tra. |
| **False Negative trong Mining** | Hard negative đào được thực chất vẫn là câu hỏi đồng nghĩa nằm ở cặp khác. | Dùng ngưỡng lọc an toàn (chỉ lấy ứng viên ngoài cụm và không quá sát điểm positive) hoặc dùng Cross-Encoder để lọc lại nhãn. |

---

## 7. Lộ trình Triển khai Đề xuất (Roadmap)

1. **Giai đoạn 1 — EDA & Tiền xử lý:** Tải `SCM-LAB/ViQP`, thống kê độ dài/cấu trúc cột, viết module chuẩn hóa tiếng Việt + tách từ, kiểm tra trùng lặp giữa `train` và `test`.
2. **Giai đoạn 2 — Baseline Zero-shot:** Đánh giá trực tiếp (chưa fine-tune) 2–3 mô hình (`vietnamese-bi-encoder`, `vietnamese-sbert`, `multilingual-e5-base`) trên tập Validation để lấy mốc chuẩn.
3. **Giai đoạn 3 — Fine-tuning & Hard Negative Mining:** Xây dựng tập `train/val` chống leakage, fine-tune với `MultipleNegativesRankingLoss`, sau đó bổ sung Hard Negatives từ BM25 và so sánh mức cải thiện F1 / MRR@10.
4. **Giai đoạn 4 — Tối ưu & Reranking:** Tìm ngưỡng $\tau^*$ trên `val`, đánh giá chính thức trên `test`, thử nghiệm thêm Cross-Encoder Reranker nếu cần nâng cao Precision.
5. **Giai đoạn 5 — Đóng gói & Demo:** Xây dựng FAISS Index, API `FastAPI` và giao diện demo `Streamlit`/`Gradio`.
