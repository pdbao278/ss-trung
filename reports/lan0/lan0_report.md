# Kết quả Baseline Lần 0 (`lan0` — PhoBERT gốc chưa fine-tune)

- **Mô hình:** `vinai/phobert-base-v2` (head phân loại khởi tạo ngẫu nhiên với `seed=42`)
- **Tập kiểm thử:** `data\lan1\test.json` (`1096` mẫu)
- **Thiết bị / Thời gian:** `cpu` / `221.43s`
- **Ngưỡng:** `0.5000`

## Chỉ số tổng thể

| Metric | Giá trị |
| :--- | :---: |
| Accuracy | `0.4973` |
| Precision | `0.4952` |
| Recall | `0.4744` |
| F1 | `0.4846` |
| ROC-AUC | `0.4884` |
| PR-AUC | `0.5052` |
| Confusion Matrix | `TP=259, FP=264, TN=286, FN=287` |

## Phân rã theo `type`

| Type | Đúng / Tổng | Accuracy |
| :--- | :---: | :---: |
| `np__action_permutation` | 94/179 | `52.51%` |
| `np__context_permutation` | 99/179 | `55.31%` |
| `np__role_permutation` | 93/192 | `48.44%` |
| `p` | 259/546 | `47.44%` |
