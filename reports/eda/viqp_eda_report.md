# Báo cáo EDA Bộ dữ liệu `SCM-LAB/ViQP`

## 1. Cấu trúc cột phát hiện

- **Source column:** `source`
- **Target column:** `target`

## 2. Thống kê từng tập dữ liệu

### Train Split

| Chỉ số | Giá trị |
| :--- | ---: |
| Tổng số dòng | 34,506 |
| Số cặp hợp lệ | 34,506 |
| Số câu hỏi duy nhất | 9,626 |
| Dòng rỗng / null | 0 |
| Cặp tự trùng (`q1 == q2`) | 18 |
| Cặp trùng hoàn toàn | 65 |
| Cặp đảo chiều (`(q2, q1)`) | 17,216 |
| Độ dài từ (min / mean / max) | 1 / 12.64 / 39 |
| Độ dài từ (p50 / p95 / p99) | 12.0 / 19.0 / 25.0 |

### Test Split

| Chỉ số | Giá trị |
| :--- | ---: |
| Tổng số dòng | 21,562 |
| Số cặp hợp lệ | 21,562 |
| Số câu hỏi duy nhất | 3,765 |
| Dòng rỗng / null | 0 |
| Cặp tự trùng (`q1 == q2`) | 10 |
| Cặp trùng hoàn toàn | 51 |
| Cặp đảo chiều (`(q2, q1)`) | 10,753 |
| Độ dài từ (min / mean / max) | 3 / 12.93 / 34 |
| Độ dài từ (p50 / p95 / p99) | 12.0 / 21.0 / 27.0 |

## 3. Kiểm tra rò rỉ giữa Train và Test (Overlap)

| Chỉ số | Giá trị |
| :--- | ---: |
| Câu hỏi trùng giữa Train và Test | 0 |
| Tỷ lệ trên câu hỏi Test duy nhất | 0.00% |
