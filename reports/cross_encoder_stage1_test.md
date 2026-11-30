# Báo cáo Đánh giá Cross-Encoder Giai đoạn 1 (Test — Văn phong chuẩn)

- **Model:** `vinai/phobert-base-v2`
- **Temperature (khóa từ dev):** `2.0109`
- **Ngưỡng (khóa từ dev):** `0.8426`

## 1. ViePAWS Test

| Tập | Số cặp | F1 | Precision | Recall | Accuracy | FPR | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ Test | 1096 | 0.9450 | 0.9467 | 0.9432 | 0.9453 | 0.0527 | 0.9856 | 0.9857 |
| Unseen (cả 2 vế mới) | 597 | 0.9420 | 0.9470 | 0.9371 | 0.9447 | 0.0482 | 0.9841 | 0.9832 |
| Baseline SBERT (Toàn bộ, τ=0.5775) | 1096 | 0.6654 | 0.4986 | 1.0000 | 0.4991 | 0.9982 | 0.7739 | 0.6968 |
| Baseline SBERT (Unseen) | 597 | 0.6485 | 0.4799 | 1.0000 | 0.4807 | 0.9968 | 0.7809 | 0.6967 |

## 2. Cặp khó viết chuẩn (`data/hard_pairs.json` — test)

| Nhóm | Báo trùng nhầm (FP) | Tìm đúng trùng (TP) | F1 | FPR |
| :--- | ---: | ---: | ---: | ---: |
| Tất cả | 0/15 | 3/15 | 0.3333 | 0.0000 |
| condition | 0/2 | 0/2 | 0.0000 | 0.0000 |
| negation | 0/4 | 1/4 | 0.4000 | 0.0000 |
| quantity | 0/3 | 0/3 | 0.0000 | 0.0000 |
| scope | 0/2 | 1/2 | 0.6667 | 0.0000 |
| time | 0/4 | 1/4 | 0.4000 | 0.0000 |
| Baseline SBERT (Tất cả) | 14/15 | 15/15 | 0.6818 | 0.9333 |

## 3. Bản viết chuẩn của bảng ví dụ bẫy logic

| Nhóm | Câu 1 | Câu 2 | Nhãn | Điểm Cross-Encoder | Dự đoán |
| :--- | :--- | :--- | :---: | ---: | :---: |
| condition | Chưa đóng học phí thì đăng ký môn được không? | Chưa đóng học phí thì có được đăng ký môn học không? | Trùng | 0.9182 | Trùng |
| negation | Chưa đóng học phí thì đăng ký môn được không? | Đã đóng học phí thì có được đăng ký môn học không? | Khác | 0.0763 | Khác |
| paraphrase | Đổi mật khẩu ở đâu vậy? | Muốn đổi mật khẩu thì vào đâu vậy? | Trùng | 0.8347 | Khác |
| scope | Máy tính HP còn bảo hành không? | Máy tính HP còn được đổi trả không? | Khác | 0.0687 | Khác |
| time | Thư viện mở cửa mấy giờ? | Thư viện đóng cửa lúc mấy giờ vậy? | Khác | 0.4500 | Khác |
