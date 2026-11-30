# Kiến trúc phân loại hai câu tiếng Việt có trùng ý hay không

> **Trạng thái thiết kế.** Phần đầu mô tả phương án PhoBERT fine-tune chia 2 giai đoạn (văn phong chuẩn trước, teencode/không dấu sau) cho `POST /api/v1/check-pair`. Repo hiện dùng SBERT để so sánh cặp và hỗ trợ bật bộ xác minh PhoBERT theo cấu hình. Xem [triển khai hiện tại](#tham-chiếu-triển-khai-hiện-tại-trong-repo).

Người dùng nhập **câu 1** và **câu 2**. Mỗi câu có thể viết chuẩn, không dấu, viết tắt hoặc dùng teencode. Khi nhấn **Kiểm tra**, người dùng nhận kết luận **Trùng ý** hoặc **Khác ý**. Mô hình đánh giá trực tiếp hai câu đã nhập.

## So sánh nhanh: Hiện tại và Đề xuất

| Hạng mục | Triển khai hiện tại | Phương án đề xuất |
| --- | --- | --- |
| So sánh cặp (`check-pair`) | SBERT bi-encoder (tùy chọn bật `pair_verifier`: PhoBERT đóng băng + logistic regression) | Fine-tune toàn bộ `vinai/phobert-base-v2` cross-encoder (đầu phân loại nhị phân) |
| Dữ liệu huấn luyện chính | ViQP (+ 78 cặp train `hard_pairs` cho `pair_verifier`) | Giai đoạn 1: ViePAWS (+ tùy chọn câu hỏi chuẩn ViQP). Giai đoạn 2: bổ sung ViLexNorm + mẫu âm khó phong cách chat + augment bỏ dấu |
| Bộ tách từ & độ dài | PyVi / Underthesea (`auto`), `max_length = 128` | Cố định 1 bộ tách từ cho cả 2 giai đoạn (lưu fingerprint; thử nghiệm tách từ vs không tách từ trên dev), `max_length = 256` |
| Tìm kiếm (`search-duplicates`) | SBERT + FAISS (+ rerank bằng `pair_verifier` khi bật) | SBERT + FAISS; có thể thay `pair_verifier` bằng PhoBERT cross-encoder mới làm reranker khi đạt chuẩn |
| Tài nguyên phục vụ | 1 backbone (~540 MB FP32, dùng chung cho SBERT và `pair_verifier`) | 2 mô hình song song (~1,1 GB FP32; dùng FP16 trên GPU 6 GB VRAM hoặc ONNX/INT8 trên CPU) |

## Quy trình huấn luyện đề xuất (2 giai đoạn)

Quy trình tách riêng **năng lực hiểu ngữ nghĩa/logic trên câu chuẩn** (Giai đoạn 1) và **khả năng chống nhiễu teencode, viết tắt, không dấu** (Giai đoạn 2). Cách chia này giúp tách bạch nguồn lỗi và giữ tập test chuẩn làm hàng rào chống hồi quy (*regression gate*) khi mở rộng sang ngôn ngữ chat.

### Giai đoạn 1: Văn phong chuẩn (nền tảng ngữ nghĩa và logic)

1. **Chốt tiền xử lý dùng chung cho cả 2 giai đoạn.** Dùng làm sạch nhẹ (chuẩn hóa Unicode NFC, bỏ ký tự vô hình, gộp khoảng trắng; giữ dấu, chữ hoa/thường, chữ số và cấu trúc câu) và cố định 1 bộ tách từ (lưu fingerprint vào checkpoint). Chạy thử nghiệm so sánh (ablation) nhanh trên dev giữa *có tách từ* (VnCoreNLP hoặc PyVi) và *không tách từ* trước khi chốt.
2. **Fine-tune trên dữ liệu chuẩn.** Fine-tune `vinai/phobert-base-v2` trên `sentence1`, `sentence2` của **ViePAWS train** (**1 = trùng ý**, **0 = khác ý**). Có thể bổ sung một phần cặp câu hỏi chuẩn từ **ViQP** (kèm mẫu âm khó đã kiểm tra sạch) để mô hình làm quen cấu trúc câu hỏi. Khi huấn luyện, augment cả hai chiều `(A, B)` và `(B, A)` để mô hình học tính đối xứng. [Tập train](data/ViePAWS/train.json) · [Tập dev](data/ViePAWS/dev.json)
3. **Chọn checkpoint, ngưỡng và kiểm tra mốc nền.** Chọn checkpoint và ngưỡng theo F1 cao nhất trên dev ViePAWS; nếu hòa F1, ưu tiên ngưỡng cao hơn để hạn chế báo trùng nhầm. Kiểm tra thêm trên các **cặp khó viết chuẩn** (phủ định, thời gian, số lượng, điều kiện như `hard_pairs` hoặc bản viết chuẩn của bảng ví dụ) để xác nhận mô hình nắm chắc logic trước khi sang Giai đoạn 2.

### Giai đoạn 2: Mở rộng sang teencode, viết tắt và không dấu

1. **Đo thực trạng trước khi huấn luyện bổ sung.** Giữ nguyên checkpoint và ngưỡng của Giai đoạn 1 để đo trên hai tập dev chat:
   - **Dev ViLexNorm (`dev.csv` của tác giả):** lọc bỏ các cặp trùng khớp sau làm sạch (`clean(original).lower() == clean(normalized).lower()` hoặc chỉ khác dấu câu/khoảng trắng) để tránh tăng điểm ảo, rồi đếm tỷ lệ cặp giữ nguyên nghĩa được dự đoán đúng nhãn `1` (ví dụ `có biến gì hong dẫy :))` và `có biến gì không vậy :))`). Báo kèm `số cặp đã lọc / tổng số cặp`.
   - **Dev câu chat (cả hai nhãn 0 và 1):** so sánh PhoBERT Giai đoạn 1 với SBERT và `pair_verifier` ở ngưỡng mặc định từng mô hình.
   - **Mốc nghiệm thu (chốt trước khi chạy dev):** **recall ≥ 90%** trên cặp trùng ý và **tỷ lệ báo trùng nhầm (FPR) ≤ 10%** trên cặp khác ý. Nếu checkpoint Giai đoạn 1 đạt cả hai mốc thì chốt luôn không cần huấn luyện bổ sung.
2. **Fine-tune bổ sung có kiểm soát (nếu một trong hai mốc chưa đạt).** Khởi tạo từ checkpoint Giai đoạn 1 với *learning rate* nhỏ hơn để hạn chế quên kiến thức ngữ nghĩa:
   - **Chống *shortcut learning*:** không trộn thêm dữ liệu chat chỉ có nhãn `1`. Bổ sung song song **nhãn 1** (cặp gốc–chuẩn hóa đã lọc từ ViLexNorm train) và **nhãn 0 trên chính phong cách chat** (mẫu âm khó tìm bằng BM25/SBERT trong ViLexNorm, mẫu đối lập đảo phủ định/thời gian/số lượng/điều kiện trên cặp chat–chuẩn, và cặp có cả hai vế đều là chat).
   - **Học câu không dấu:** augment bỏ dấu ngẫu nhiên trên 10–20% mẫu train cho **cả nhãn 0 và nhãn 1** để tránh lệch nhãn.
   - **Tỷ lệ trộn:** khống chế tỷ lệ dữ liệu chat/ViLexNorm ở mức 20–30% mỗi epoch và ghi lại chính xác tỷ lệ lấy mẫu.
3. **Chọn ngưỡng và tiêu chí chuyển đổi (Go/No-Go).** Áp dụng **Temperature Scaling** trên dev để hiệu chỉnh xác suất đầu ra. Chọn ngưỡng theo ràng buộc đa tiêu chí: ưu tiên ngưỡng đạt **FPR ≤ 10%** trên dev câu chat rồi tối đa hóa Recall/F1, đồng thời kiểm tra **không hồi quy** trên tập câu chuẩn (F1 dev ViePAWS đạt tối thiểu mức Giai đoạn 1 và không tụt trên cặp khó viết chuẩn). Chọn checkpoint Giai đoạn 2 nếu đạt đủ các điều kiện trên; ngược lại giữ cấu hình hiện tại cho demo và ghi lại chỉ số còn thiếu.

**Đánh giá cuối.** Khóa checkpoint, tham số hiệu chỉnh và ngưỡng trước khi chạy test:
- **Test ViePAWS:** báo precision, recall, F1 trên toàn bộ **1.096 cặp** và riêng trên **597 cặp** có cả hai vế chưa xuất hiện trong train, kèm kết quả trên cặp khó viết chuẩn.
- **Test ViLexNorm:** báo tỷ lệ cặp gốc–chuẩn hóa (sau khi lọc cặp trùng khớp) được dự đoán trùng ý, kèm `số cặp đã lọc / tổng số cặp`.
- **Test câu chat:** báo precision, recall, F1 và FPR kèm số mẫu theo từng nhóm (1 vế chat–1 vế chuẩn, 2 vế chat/không dấu, viết tắt đa nghĩa, phủ định/thời gian/điều kiện).

## Luồng so sánh cặp đề xuất

Trong phương án đề xuất, `check-pair` dùng **một PhoBERT cross-encoder** để đọc hai câu trong cùng một lượt. Ví dụ, trong cặp “đổi mk ở đâu?” và “đổi mật khẩu ở đâu?”, mô hình dùng ngữ cảnh phần còn lại của hai câu để xác định nghĩa của `mk`. Nhánh này dùng checkpoint đã fine-tune, tokenizer, bộ tách từ, tham số hiệu chỉnh và ngưỡng đi kèm checkpoint (kiểm tra fingerprint khi khởi động API).

```mermaid
flowchart LR
    A["Câu 1"] --> P["Làm sạch nhẹ, kiểm tra biên và tách từ"]
    B["Câu 2"] --> P
    P -->|"Trùng khớp sau làm sạch"| Y["Trùng ý (1,0)"]
    P -->|"Khác chuỗi"| M["PhoBERT đọc cặp câu (max 256 token)"]
    M --> D{"Điểm hiệu chỉnh đạt ngưỡng?"}
    D -->|"Có"| Y2["Trùng ý"]
    D -->|"Không"| N["Khác ý"]
```

- **Đầu vào và trường hợp biên.** Chuẩn hóa Unicode NFC, bỏ ký tự vô hình và gộp khoảng trắng; giữ dấu, chữ hoa/thường, chữ số và cách viết chat. Từ chối yêu cầu (HTTP 422) nếu có câu rỗng sau làm sạch. Nếu hai câu giống hệt nhau sau làm sạch nhẹ, trả ngay `score = 1.0`, `is_duplicate = True`. Dùng cùng bộ tách từ khi huấn luyện và khi phục vụ; các cách viết như `ko`, `k`, `đc` được học theo ngữ cảnh thay vì dùng từ điển thay thế cứng.
- **Chấm cặp.** Khởi tạo từ `vinai/phobert-base-v2`, thêm đầu phân loại nhị phân và fine-tune toàn bộ encoder với `max_length = 256` và `truncation="longest_first"` để tránh cắt cụt vế thứ hai. Để đảm bảo tính đối xứng `f(A, B) = f(B, A)` khi phục vụ, sắp xếp hai câu theo thứ tự từ điển **sau khi làm sạch** (`min(s1, s2), max(s1, s2)`) cho 1 lượt suy luận, hoặc chạy 1 batch gồm 2 chiều `[(s1, s2), (s2, s1)]` và lấy trung bình xác suất sau hiệu chỉnh. [PhoBERT-base-v2](https://huggingface.co/vinai/phobert-base-v2)
- **Trả kết quả.** Tái sử dụng hai trường `question_1`, `question_2` của `POST /api/v1/check-pair`. Giao diện hiển thị **Trùng ý** khi điểm đạt ngưỡng, **Khác ý** khi thấp hơn. Endpoint dùng ngưỡng đi kèm checkpoint nếu yêu cầu thiếu trường tùy chọn `threshold`. [Giao diện](app/demo.py) · [API](api/main.py)
- **Tra cứu, thêm câu trong kho và tài nguyên.** `POST /api/v1/search-duplicates` và `POST /api/v1/index/add` dùng SBERT và FAISS. Khi PhoBERT cross-encoder mới vượt trội `pair_verifier` trên tập khó và tập chat, có thể thay `pair_verifier` bằng PhoBERT mới làm reranker chấm theo lô cho ứng viên từ FAISS. Lưu ý nút cổ chai ở tầng truy xuất đầu tiên khi câu truy vấn chứa teencode/không dấu: ngắn hạn có thể mở rộng số ứng viên từ 20 lên 30–50 hoặc kết hợp truy xuất lai (FAISS + BM25/character n-gram); dài hạn nên fine-tune bổ sung SBERT trên cặp `(chat/không dấu, chuẩn)`. Khi phục vụ song song SBERT và PhoBERT mới (~1,1 GB FP32), ưu tiên FP16 trên GPU (6 GB VRAM) hoặc ONNX/INT8 trên CPU.

## Ví dụ về hai nhãn khi có viết tắt và teencode

Gán **1 (Trùng ý)** khi hai câu truyền đạt cùng nội dung hoặc hỏi cùng một thông tin, với cùng đối tượng và điều kiện. Gán **0 (Khác ý)** nếu một thay đổi làm khác điều được khẳng định hoặc câu trả lời cần đưa ra. Các câu dưới đây minh họa đầu ra mong đợi của ứng dụng.

| Câu 1 | Câu 2 | Nhãn mong đợi | Điểm cần học |
| --- | --- | --- | --- |
| `chưa đóng hp thì đk môn đc ko?` | Chưa đóng học phí thì có được đăng ký môn học không? | 1 | Hiểu viết tắt và giữ nguyên điều kiện “chưa đóng”. |
| `chưa đóng hp thì đk môn đc ko?` | Đã đóng học phí thì có được đăng ký môn học không? | 0 | Chỉ một từ làm đổi điều kiện đăng ký. |
| `doi mk o dau v?` | `mún đổi pass thì vào đâu z?` | 1 | Cả hai câu đều là văn nói trên chat, một bên viết không dấu. |
| `máy HP còn bh ko?` | Máy tính HP còn được đổi trả không? | 0 | “HP” là hãng máy. Bảo hành và đổi trả là hai chính sách khác nhau. |
| `tv mở cửa mấy h?` | `thư viện đóng cửa lúc mấy h v?` | 0 | Cùng địa điểm và chủ đề, nhưng mỗi câu hỏi một mốc giờ. |

## Dữ liệu huấn luyện và đánh giá

**Dùng ViePAWS làm bộ dữ liệu chính cho Giai đoạn 1.** Mỗi dòng đã có hai câu tiếng Việt (`sentence1`, `sentence2`) và nhãn số nguyên (`label`). Giá trị **1** nghĩa là hai câu trùng ý, **0** nghĩa là hai câu khác ý. Có thể fine-tune PhoBERT trực tiếp với nhãn do tác giả công bố. ViePAWS lấy câu từ Wikipedia và có nhiều cặp giống từ nhưng khác vai trò, sự kiện hoặc ngữ cảnh. [Nguồn ViePAWS](https://huggingface.co/datasets/ngwgsang/ViePAWS)

| Tập gốc đã tải | Nhãn 0 | Nhãn 1 | Tổng | Mục đích |
| --- | ---: | ---: | ---: | --- |
| [train.json](data/ViePAWS/train.json) | 4.412 | 4.448 | 8.860 | Huấn luyện PhoBERT (Giai đoạn 1) |
| [dev.json](data/ViePAWS/dev.json) | 565 | 541 | 1.106 | Chọn checkpoint và ngưỡng |
| [test.json](data/ViePAWS/test.json) | 550 | 546 | 1.096 | Đánh giá cuối cùng |
| **Tổng** | **5.527** | **5.535** | **11.062** | |

Ba tệp trên giữ nguyên nội dung bản phát hành `f70072c`. Tệp `dev .json` trên nguồn được lưu thành `dev.json` trong repo. Các số trong bảng được đếm trực tiếp từ tệp. [Bản phát hành ViePAWS](https://huggingface.co/datasets/ngwgsang/ViePAWS/tree/f70072cf1928a19350eb247eaaf5a3dc5df360dd)

Trong **1.096 cặp test ViePAWS**, **499 cặp** có ít nhất một vế nguyên văn đã xuất hiện trong train. Báo thêm kết quả trên **597 cặp** có cả hai vế chưa xuất hiện trong train để đo khả năng tổng quát hóa sang câu mới. [Tập train](data/ViePAWS/train.json) · [Tập test](data/ViePAWS/test.json)

**Dữ liệu câu hỏi bổ trợ (ViQP và cặp khó chuẩn).** Vì ViePAWS chủ yếu là câu trần thuật Wikipedia, có thể lấy thêm một phần câu hỏi từ tập train **ViQP** (kèm mẫu âm khó đã kiểm tra sạch) vào Giai đoạn 1 để tăng độ phủ dạng câu hỏi, đồng thời dùng `data/hard_pairs.json` (và bản viết chuẩn của các ví dụ bẫy logic) để kiểm tra khả năng bắt phủ định, thời gian, số lượng và điều kiện.

**Các tập ViLexNorm cho Giai đoạn 2.** Tệp CSV trong repo có **10.463 cặp** với hai cột `original`, `normalized` (và `input`, `output` đã tách token), nhưng thiếu cột nhãn 0/1 và cột chia tập. Khi triển khai Giai đoạn 2, dùng bản chia chính thức `train.csv`, `dev.csv`, `test.csv` của tác giả và **lọc bỏ các cặp trùng khớp sau làm sạch** (hoặc chỉ khác dấu câu/khoảng trắng). Khi dùng `train.csv` cho huấn luyện bổ sung, bắt buộc tạo kèm **nhãn 0 trên phong cách chat** (hard negatives BM25/SBERT và biến đổi đối lập phủ định/thời gian/điều kiện) để tránh mô hình học đường tắt theo phong cách câu. [Tệp CSV trong repo](data/ViLexNorm/ViLexNorm.csv) · [Các tập train/dev/test của tác giả](https://github.com/ngxtnhi/ViLexNorm/tree/main/data)

**Tập câu chat cần bổ sung (`data/chat_pairs/`).** Gán nhãn 0 và 1 theo quy tắc ở mục ví dụ, quy mô tối thiểu **200–300 cặp cho `dev.jsonl`** và **300–500 cặp cho `test.jsonl`** (cân bằng khoảng 50% nhãn 0 / 50% nhãn 1 để sai số mỗi mẫu dưới 1%). Phân bổ đều bốn nhóm: (1) một vế chat–một vế chuẩn, (2) cả hai vế đều chat/không dấu, (3) viết tắt đa nghĩa theo ngữ cảnh, và (4) cặp gần giống câu chữ nhưng khác ý do phủ định, số lượng, thời gian hoặc điều kiện. Chia dev/test theo **nhóm câu gốc (cluster-level split)** và kiểm tra không rò rỉ với tập train; dùng dev để chọn mô hình/ngưỡng và giữ test cho lần đánh giá cuối.

## Tham chiếu triển khai hiện tại trong repo

Các mục dưới đây mô tả phiên bản đã có, gồm bộ xác minh dùng PhoBERT đóng băng và chức năng tìm câu trong kho. Các kết quả ở phần này thuộc phiên bản đó. Quy trình fine-tune với ViePAWS và ViLexNorm ở đầu tài liệu là thiết kế cho phiên bản kế tiếp.

### 1. Sơ đồ tổng thể

```mermaid
flowchart LR
    subgraph Offline["Chuẩn bị dữ liệu và huấn luyện"]
        V["ViQP"] --> D["Làm sạch, gom cụm, chia tập và tạo mẫu âm"]
        D --> T["Fine-tune SBERT"]
        T --> M["Checkpoint SBERT"]
        D --> E["Validation và test"]
        M --> E
        E --> N["Ngưỡng cosine"]
        D --> C["Kho câu hỏi"]
        C --> I["Tạo chỉ mục FAISS"]
        M --> I
        M --> H["Huấn luyện bộ xác minh"]
        P["Các cặp khó tiếng Việt"] --> H
        H --> J["Trọng số và ngưỡng xác minh"]
    end
    subgraph Online["Suy luận qua API"]
        U["Streamlit hoặc HTTP client"] --> A["FastAPI"]
        A --> R["DuplicateDetector"]
        R --> O["Điểm, ngưỡng và kết luận"]
    end
    M --> R
    N --> R
    I --> R
    J -. "Bật tùy chọn" .-> R
```

### 2. Chuẩn bị dữ liệu ViQP

1. **Đọc dữ liệu gốc.** Repo tải `SCM-LAB/ViQP` từ Hugging Face. Hai cột `source` và `target` chứa các cách diễn đạt cùng ý. Dữ liệu gốc có **34.506 dòng train** và **21.562 dòng test**. [Báo cáo EDA](reports/eda/viqp_eda_report.md)
2. **Làm sạch và loại cặp lặp.** `TextPreprocessor.clean` chuẩn hóa Unicode NFC, bỏ ký tự vô hình và gộp khoảng trắng. Bộ dựng dữ liệu bỏ cặp rỗng, cặp tự trùng và cặp đã xuất hiện theo một trong hai thứ tự. Cặp train chứa câu xuất hiện trong test cũng bị loại. [Tiền xử lý](src/preprocessing.py) · [Bộ dựng dữ liệu](src/dataset_builder.py)
3. **Gom cụm và chia validation.** Mỗi câu là một đỉnh và mỗi cặp cùng ý là một cạnh. Các thành phần liên thông trở thành cụm. Repo giữ tập test gốc, còn khoảng **12% số cụm** từ phần train được đưa sang validation với seed `42`. Chia theo cụm tránh đưa các cách diễn đạt của cùng một cụm vào cả train lẫn validation. [Cấu hình](configs/train_config.yaml)
4. **Tách từ và tạo mẫu âm.** `TextPreprocessor.process` tách từ tiếng Việt, ưu tiên PyVi rồi thử Underthesea nếu cấu hình `auto`. Cấu hình hiện tại giữ nguyên chữ hoa/thường trong đầu vào mô hình. Để tìm mẫu âm khó, BM25 xếp hạng câu cùng tập theo độ trùng từ và chọn ứng viên ở cụm khác. Validation/test ghép một mẫu âm cho mỗi mẫu dương, với tỷ lệ mục tiêu khoảng một nửa là BM25 và phần còn lại lấy ngẫu nhiên. Nhãn âm ở bước này dựa trên cụm nên vẫn có thể chứa cặp thực sự cùng ý. [Mã tạo mẫu âm](src/dataset_builder.py) · [Ví dụ trong báo cáo](reports/eval_trained.md#3-mẫu-lỗi-tiêu-biểu-trên-test)
5. **Xuất Parquet.** Câu đã tách từ được lưu cùng câu gốc để tái sử dụng khi huấn luyện, đánh giá và tạo chỉ mục. [Thư mục dữ liệu đã xử lý](data/processed)

| Tệp trong `data/processed/` | Đầu ra |
| --- | --- |
| `train_triplets.parquet` | Câu gốc `anchor`, câu cùng ý `positive` và câu âm khó `negative` |
| `val_pairs.parquet` | Cặp có nhãn để chọn checkpoint và ngưỡng |
| `test_pairs.parquet` | Cặp có nhãn để đo kết quả cuối |
| `corpus.parquet` | Câu gốc, câu đã xử lý, ID cụm và tập của từng câu |

### 3. Huấn luyện SBERT, chọn ngưỡng và tạo chỉ mục

1. **Đo baseline.** Chạy `src.evaluate --mode zero-shot` để đo mô hình gốc `bkai-foundation-models/vietnamese-bi-encoder` trước khi fine-tune.
2. **Fine-tune.** `src.train_sbert` đọc các bộ ba và dùng `CachedMultipleNegativesRankingLoss` để tăng điểm cho cặp cùng ý so với các mẫu âm. Cấu hình hiện tại dùng 3 epoch, batch 64, mini-batch 16 và độ dài tối đa 128 token. Repo chọn checkpoint theo average precision trên validation và lưu tại `artifacts/model/best/`. [Mã huấn luyện](src/train_sbert.py) · [Cấu hình](configs/train_config.yaml)
3. **Chọn ngưỡng.** `src.evaluate --mode trained` tính cosine cho từng cặp, chọn ngưỡng tối đa hóa F1 trên validation rồi áp dụng ngưỡng đó lên test. Ngưỡng của checkpoint hiện tại là **0,5775**. Phép đo truy xuất lấy kho câu của tập test, bỏ chính câu truy vấn và kiểm tra ứng viên cùng cụm trong top-k. Báo cáo ViQP ghi nhận F1 test **97,48%** và Recall@5 **99,87%**. [Mã đánh giá](src/evaluate.py) · [Ngưỡng SBERT](artifacts/threshold.json) · [Báo cáo ViQP](reports/evaluation_report.md)
4. **Tạo chỉ mục phục vụ API.** `src.indexer` mã hóa cả kho thành **13.391 vector, mỗi vector 768 chiều** với checkpoint hiện tại. Các vector được chuẩn hóa L2 nên inner product trong `FAISS IndexFlatIP` tương đương cosine. Chỉ mục và metadata đi cùng nhau để chuyển ID FAISS thành câu gốc. Kho phục vụ API gồm câu từ train, validation và test. [Mã tạo chỉ mục](src/indexer.py) · [Tệp chỉ mục](artifacts/faiss_index)

### 4. Xử lý một yêu cầu qua API

Khi khởi động, FastAPI tạo `DuplicateDetector`, nạp mô hình, ngưỡng và FAISS. Nếu đặt `VIQP_PAIR_VERIFIER`, API cũng nạp trọng số của bộ xác minh và kiểm tra dấu vân tay của checkpoint, tokenizer và cấu hình tiền xử lý. Tệp thiếu hoặc không tương thích làm API báo lỗi khi khởi động. [FastAPI](api/main.py) · [Nạp mô hình và chỉ mục](src/inference.py) · [Kiểm tra trọng số](src/pair_verifier.py)

#### So sánh hai câu với `POST /api/v1/check-pair`

1. Kiểm tra hai trường `question_1` và `question_2`, rồi làm sạch và tách từ.
2. **Chế độ SBERT mặc định.** Mã hóa từng câu độc lập, chuẩn hóa vector và tính cosine.
3. **Chế độ xác minh.** Đưa hai câu đã xử lý vào PhoBERT trong cùng một lượt và lấy điểm từ bộ phân loại cặp. Đường này gọi trực tiếp bộ xác minh.
4. So sánh điểm với ngưỡng của chế độ đang chạy hoặc ngưỡng được gửi trong yêu cầu. Kết luận trùng khi `score >= threshold`. API trả `similarity_score`, `is_duplicate`, `threshold` và `latency_ms`. [Mã xử lý cặp](src/inference.py)

#### Tìm ứng viên với `POST /api/v1/search-duplicates`

1. Làm sạch và tách từ trường `query`, sau đó tạo vector SBERT đã chuẩn hóa.
2. FAISS lấy tối đa `top_k` kết quả ở chế độ mặc định. Khi bật xác minh, FAISS lấy tối đa `max(top_k, 20)` ứng viên, giới hạn theo số mục thực có trong chỉ mục.
3. Nếu bật xác minh, ghép câu truy vấn với từng ứng viên, chấm theo lô, sắp xếp theo điểm mới và lấy lại tối đa `top_k` kết quả.
4. Trả danh sách xếp hạng gồm câu gốc, điểm, metadata và cờ `is_duplicate`. Ứng viên dưới ngưỡng vẫn có thể xuất hiện trong danh sách với cờ `false`. Chất lượng của bộ xác minh phụ thuộc vào việc FAISS có lấy được ứng viên phù hợp ở bước đầu. [Mã tìm kiếm](src/inference.py)

#### Xem trạng thái và thêm câu

| Endpoint | Hành vi |
| --- | --- |
| `GET /health` | Trả trạng thái API, tên mô hình, ngưỡng đang dùng và số vector trong FAISS |
| `POST /api/v1/index/add` | Làm sạch, tách từ, tạo vector SBERT rồi thêm cùng metadata vào chỉ mục đang chạy. Câu mới tìm được ngay trong tiến trình hiện tại và mất khi khởi động lại |

### 5. Bộ xác minh xử lý cặp khó như thế nào

1. **Dữ liệu thử nghiệm.** Mỗi nhóm trong `data/hard_pairs.json` có một câu gốc, một câu cùng ý và một câu khác ý. Các nhóm phủ định, thời gian, số lượng, điều kiện và phạm vi câu hỏi được chia thành **78 cặp train, 24 cặp validation, 30 cặp test**. Các cặp đã thảo luận nằm trong tập ví dụ riêng. Mã đọc dữ liệu kiểm tra câu trùng chéo sau tiền xử lý. [Dữ liệu cặp khó](data/hard_pairs.json) · [Mã đọc và huấn luyện](src/train_pair_verifier.py)
2. **Đọc chung hai câu.** Bộ xác minh sắp xếp hai câu theo thứ tự cố định để đảo đầu vào vẫn cho cùng điểm. Tokenizer đóng gói cả cặp, giới hạn tổng độ dài theo cấu hình 128 token và đưa qua backbone PhoBERT của checkpoint SBERT.
3. **Tạo đặc trưng.** Mô hình ghép vector token đầu với độ chênh giữa hai vector trung bình của từng vế. Bộ phân loại nhận thêm các tín hiệu về số lần phủ định, đối lập như “trước/sau” và khác biệt số. Các tín hiệu này đi vào bộ phân loại cùng đặc trưng ngữ cảnh. [Mã tạo đặc trưng](src/pair_verifier.py)
4. **Huấn luyện và ra quyết định.** Repo giữ cố định trọng số PhoBERT và chỉ huấn luyện logistic regression. Ngưỡng **0,3667** được chọn trên validation của tập cặp khó. Hai câu giống hệt nhau sau tiền xử lý được cho điểm `1,0`. Tệp `artifacts/pair_verifier.json` lưu hệ số, ngưỡng và dấu vân tay của mô hình.

Ở ngưỡng hiện tại, mô hình báo **trùng** cho “Tôi muốn đi chơi” và “Tôi không thể không muốn đi chơi...” với điểm **0,8926**. Khi đổi câu thứ hai thành “Tôi không muốn đi chơi”, điểm giảm còn **0,0465** và mô hình báo **khác ý**. Trên 30 cặp test khó, số cặp bị báo trùng nhầm giảm từ **14/15 xuống 7/15**, còn số cặp trùng được tìm đúng giảm từ **15/15 xuống 13/15**. Tính năng được bật theo cấu hình vì đây là kết quả trên một tập thử nhỏ. [Báo cáo cặp khó](reports/pair_verifier.md)

### 6. Chạy lại kiến trúc hiện tại

Các lệnh dưới đây chạy từ thư mục gốc repo, sau khi đã cài môi trường theo [README](README.md#2-cài-đặt-môi-trường).

#### Tạo lại dữ liệu, checkpoint và FAISS

```powershell
python -m src.eda --output-dir reports/eda
python -m src.dataset_builder --config configs/train_config.yaml
python -m src.evaluate --config configs/train_config.yaml --mode zero-shot
python -m src.train_sbert --config configs/train_config.yaml
python -m src.evaluate --config configs/train_config.yaml --mode trained
python -m src.indexer --config configs/train_config.yaml
```

Có thể chạy API với các tệp có sẵn trong repo sau khi tải đủ trọng số SBERT và tệp chỉ mục FAISS qua Git LFS. Cấu hình fine-tune SBERT được thiết kế cho môi trường GPU 6 GB VRAM. Bộ xác minh nhẹ đã được huấn luyện thử trên CPU.

#### Tạo bộ xác minh và bật khi khởi động API

```powershell
python -m src.train_pair_verifier --config configs/train_config.yaml
$env:VIQP_PAIR_VERIFIER = 'artifacts/pair_verifier.json'
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Ở terminal khác, chạy `streamlit run app/demo.py --server.port 8501` để mở demo.

Nếu đổi tiền xử lý hoặc bộ tách từ của SBERT, chạy lại `src.dataset_builder` để tạo các tệp Parquet trước khi tạo chỉ mục. `src.indexer` lấy văn bản đã xử lý từ `corpus.parquet`. Nếu huấn luyện lại SBERT, dùng dữ liệu vừa tạo. Nếu chỉ đổi checkpoint và giữ nguyên tiền xử lý, có thể tái sử dụng các tệp Parquet. [Mã tạo chỉ mục](src/indexer.py)

Sau khi đổi checkpoint SBERT hoặc tiền xử lý, chạy `src.evaluate --mode trained` để đo lại ngưỡng SBERT, rồi chạy `src.indexer`. Nếu cần bật bộ xác minh, chạy lại `src.train_pair_verifier` sau khi cập nhật ngưỡng SBERT. Dùng cùng tệp cấu hình cho các lệnh và khởi động lại API sau khi cập nhật các tệp. [Mã lưu ngưỡng](src/evaluate.py) · [Mã huấn luyện bộ xác minh](src/train_pair_verifier.py)

Xem yêu cầu thiết kế tại [SPEC.md](SPEC.md).
