# Tổng quan Mô hình & Dataset (Bài toán So sánh 2 Câu Tiếng Việt Trùng Ý — Văn phong Chuẩn)

> Tài liệu tóm tắt ngắn gọn lựa chọn mô hình, các bộ dữ liệu liên quan trong cấu hình hiện tại và ưu/nhược điểm của từng thành phần. Chi tiết kỹ thuật xem thêm tại [SPEC.md](SPEC.md) và [KIEN_TRUC.md](KIEN_TRUC.md).

---

## 1. Mô hình đang sử dụng

- **Mô hình:** **`vinai/phobert-base-v2`** theo kiến trúc **Cross-Encoder** phân loại nhị phân (`AutoModelForSequenceClassification`, `num_labels = 2`: `1 = Trùng ý`, `0 = Khác ý`).
- **Cấu hình phục vụ hiện tại** ([cross_encoder_config.yaml](configs/cross_encoder_config.yaml) & [metadata.json](artifacts/cross_encoder/best/metadata.json)):
  - Tiền xử lý: `NFC`, xóa ký tự vô hình, giữ dấu & chữ hoa/thường (`lowercase: false`), tách từ **`pyvi`**.
  - Đóng gói cặp: `max_length = 256`, `truncation = "longest_first"`.
  - Đối xứng & hiệu chỉnh: `symmetry_mode = "canonical_sort"`, **Temperature Scaling** (`temperature ≈ 2.0109`), ngưỡng mặc định `threshold ≈ 0.8426`.

### Vì sao chọn PhoBERT Cross-Encoder?
1. **Phù hợp đặc thù tiếng Việt:** `phobert-base-v2` được tiền huấn luyện chuyên sâu cho tiếng Việt; kết hợp tách từ `pyvi` giúp nhận diện đúng ranh giới từ ghép.
2. **Đọc chéo 2 câu cùng lúc (*Cross-Attention*):** Thay vì nén từng câu thành vector độc lập như Bi-Encoder (SBERT), Cross-Encoder cho các token của 2 câu tương tác trực tiếp với nhau, nhờ đó bắt nhạy các chi tiết quyết định nghĩa như **phủ định** (*đã / chưa / không*), **điều kiện**, **mốc thời gian** và **số lượng**.
3. **Gọn nhẹ cho bài toán `check-pair`:** Chỉ cần nạp 1 mô hình (~540 MB FP32, hỗ trợ `fp16`), chạy ổn trên GPU `6 GB VRAM` hoặc CPU mà không cần hệ thống FAISS/Vector DB.
4. **Đảm bảo nhất quán khi phục vụ:** Có cơ chế đối xứng `f(A, B) == f(B, A)`, hiệu chỉnh xác suất (Temperature Scaling) và kiểm tra SHA-256 `fingerprint` (*fail-fast*) giữa trọng số, tokenizer và tiền xử lý.

### Ưu & Nhược điểm của Mô hình

| Ưu điểm | Nhược điểm |
| :--- | :--- |
| Độ chính xác ngữ nghĩa và phân biệt bẫy logic (phủ định, điều kiện, thời gian) cao hơn so khớp cosine Bi-Encoder. | Tốn chi phí suy luận theo từng cặp $O(N)$, không phù hợp tự tìm kiếm trên kho hàng chục nghìn câu nếu không có tầng lọc thô phía trước. |
| Đảm bảo bất biến hoán vị (`canonical_sort` / `bidirectional_avg`) và xác suất được hiệu chỉnh mượt qua Temperature Scaling. | Giới hạn đầu vào tối đa **256 token** của PhoBERT (`longest_first` giúp không cắt cụt hoàn toàn vế 2 nhưng vẫn giới hạn đoạn văn quá dài). |
| Triển khai đơn giản (1 model), kiểm soát toàn vẹn artifact chặt bằng `fingerprint`. | Nhạy với văn bản sai chuẩn (teencode, viết tắt, mất dấu) nếu chưa được fine-tune bổ sung *(hiện xếp ngoài phạm vi phiên bản này)*. |

---

## 2. Dataset Tiếng Việt (Văn phong Chuẩn)

### 2.1. So sánh Ưu & Nhược điểm các Dataset hiện nay

| Dataset | Loại bài toán & Nhãn | Ưu điểm | Nhược điểm / Lưu ý |
| :--- | :--- | :--- | :--- |
| **ViePAWS** (`data/ViePAWS`) | Paraphrase đối kháng (`0 / 1`). | • Có sẵn nhãn `0 / 1` cân bằng.<br>• Nhiều cặp giống từ vựng nhưng khác vai trò/ngữ cảnh, chống đoán theo trùng từ khóa. | • Chủ yếu là câu trần thuật (Wikipedia), ít dạng câu hỏi.<br>• Có một phần câu trùng vế giữa train và test nên cần tách đánh giá riêng cặp mới hoàn toàn. |
| **ViANLI** (`uitnlp/ViANLI`) | Adversarial NLI (`3` nhãn). | • Được tạo đối kháng để đánh lừa PhoBERT/XLM-R, rất giàu bẫy phủ định (*không, chưa, chẳng, cấm...*). | • Không có sẵn 2 nhãn `0 / 1` trùng ý; chỉ trích `contradiction` làm mẫu `0` và cần giữ dữ liệu replay để cân bằng `0 : 1`. |
| **ViQP** (`data/processed`, nguồn `SCM-LAB/ViQP`) | Câu hỏi đồng nghĩa (gốc `1`, mẫu âm sinh BM25). | • Bổ sung đa dạng mẫu câu hỏi tiếng Việt tự nhiên (câu nghi vấn). | • Thiếu nhãn `0` chuẩn từ gốc; mẫu âm sinh theo cụm dễ lẫn nhãn âm giả (*false negatives*). |
| **ViSP** (`ngwgsang/ViSP`) | Paraphrase đa miền (gốc câu – paraphrase `1`). | • Diễn đạt tiếng Việt chuẩn rất tự nhiên, phong phú từ vựng hơn `ViePAWS`. | • Gốc thiếu nhãn `0` chuẩn (cần tự tạo hard negatives); mật độ bẫy phủ định không cao bằng `ViANLI`. |

### 2.2. Các Dataset tôi chọn

| Vòng | Dataset chọn | Nguồn / Thư mục | Vai trò & Cách dùng |
| :---: | :--- | :--- | :--- |
| **1 (Base)** | **ViePAWS** | `data/ViePAWS` | Bộ nền chính thức (`0 / 1` cân bằng) để train Baseline, hiệu chỉnh `dev` và đánh giá `test`. |
| **2 (Kế thừa)** | **ViANLI_negation** | `data/ViANLI_negation` *(lọc từ `uitnlp/ViANLI`)* | Trích nhãn `contradiction` có chứa từ phủ định (gán nhãn `0` Khác ý), train kế thừa kèm replay `ViePAWS` để vá bẫy phủ định. |

#### Chi tiết số lượng từng tập của ViePAWS (`11.062` cặp)

| Tập | Tổng số cặp | Nhãn `1` (`p` — Trùng ý) | Nhãn `0` (Khác ý) | Chi tiết nhóm nhãn `0` |
| :--- | :---: | :---: | :---: | :--- |
| **`train`** (`data/ViePAWS/train.json`) | **8.860** | 4.448 | 4.412 | `np__action_permutation`: 1.603 · `np__context_permutation`: 1.419 · `np__role_permutation`: 1.390 |
| **`dev`** (`data/ViePAWS/dev.json`) | **1.106** | 541 | 565 | `np__action_permutation`: 201 · `np__context_permutation`: 181 · `np__role_permutation`: 183 |
| **`test`** (`data/ViePAWS/test.json`) | **1.096** | 546 | 550 | `np__action_permutation`: 179 · `np__context_permutation`: 179 · `np__role_permutation`: 192 |

*(Khi train với `bidirectional_augment: true`, tập `train` được nhân đôi theo 2 chiều `(A, B)` và `(B, A)` trừ các cặp trùng chuỗi hoàn toàn, thành **17.707** mẫu.)*

> **Ghi chú ngoài phạm vi:** Không dùng bộ tự tạo `Hard Pairs` và không đưa `ViQP`/`ViSP` vào lộ trình chính; các bộ dữ liệu chat/teencode/không dấu (như **ViLexNorm**) xếp sang pha mở rộng sau.

---

## 3. Baseline & Lộ trình Kế thừa

1. **Mốc Baseline (Vòng 1 — đã có sẵn checkpoint):**
   - Dùng **`vinai/phobert-base-v2` Cross-Encoder** (tách từ `pyvi`, đối xứng `canonical_sort`, hiệu chỉnh Temperature Scaling) train trên **`ViePAWS`** — chính là checkpoint `stage = 1` đang chạy tại [artifacts/cross_encoder/best](artifacts/cross_encoder/best).
2. **Kế thừa sang Vòng 2 (`ViePAWS` + `ViANLI_negation`):**
   - Khởi tạo từ checkpoint Vòng 1, giữ dữ liệu replay `ViePAWS` kèm giảm `learning_rate` để học thêm bẫy phủ định từ `data/ViANLI_negation` mà không quên kiến thức gốc.
   - Fit lại **Temperature Scaling**, chọn lại ngưỡng trên `dev` hỗn hợp và kiểm tra **không hồi quy** trên `ViePAWS test`, đồng thời đo mức giảm báo trùng nhầm (**FPR**) trên `data/ViANLI_negation/test.json`.
