# Báo cáo Đánh giá Cross-Encoder Giai đoạn 1 (Dev)

- **Model:** `vinai/phobert-base-v2`
- **Temperature:** `2.0109`
- **Ngưỡng (chọn trên dev ViePAWS):** `0.8426`

## 1. ViePAWS Dev

| Số cặp | F1 | Precision | Recall | Accuracy | FPR | ROC-AUC | PR-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1106 | 0.9321 | 0.9382 | 0.9261 | 0.9340 | 0.0584 | 0.9768 | 0.9684 |

## 2. Cặp khó chuẩn (Validation)

- F1=0.4000, Recall=0.2500, FPR=0.0000 (0/12 báo trùng nhầm)
