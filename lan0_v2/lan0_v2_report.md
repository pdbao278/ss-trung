# Kết quả Baseline Lần 0 v2 (`lan0_v2` — Bi-Encoder chưa fine-tune trên ViePAWS)

- **Mô hình:** `bkai-foundation-models/vietnamese-bi-encoder` (Bi-Encoder, cosine similarity chuẩn hóa về `[0, 1]`)
- **Tập kiểm thử:** `data\lan1\test.json` (`1096` mẫu)
- **Thiết bị / Thời gian:** `cpu` / `102.61s`
- **Ngưỡng:** `0.5000`

## Chỉ số tổng thể

| Metric | Giá trị |
| :--- | :---: |
| Accuracy | `0.4991` |
| Precision | `0.4986` |
| Recall | `1.0000` |
| F1 | `0.6654` |
| ROC-AUC | `0.7322` |
| PR-AUC | `0.6558` |
| Confusion Matrix | `TP=546, FP=549, TN=1, FN=0` |

## Phân rã theo `type`

| Type | Đúng / Tổng | Accuracy |
| :--- | :---: | :---: |
| `np__action_permutation` | 0/179 | `0.00%` |
| `np__context_permutation` | 0/179 | `0.00%` |
| `np__role_permutation` | 1/192 | `0.52%` |
| `p` | 546/546 | `100.00%` |
