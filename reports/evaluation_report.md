# Báo cáo So sánh Hiệu năng: Zero-shot vs Fine-tuned Sentence-BERT

## 1. Kết quả trên tập Test (Ngưỡng chọn từ Validation)

| Mô hình | Threshold | Test F1 | Precision | Recall | ROC-AUC | PR-AUC | MRR@10 | Recall@1 | Recall@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot (`bkai-foundation-models/vietnamese-bi-encoder`) | 0.5467 | 0.9694 | 0.9562 | 0.9830 | 0.9964 | 0.9961 | 0.9971 | 0.9960 | 0.9981 |
| Fine-tuned (`artifacts/model/best`) | 0.5775 | 0.9748 | 0.9643 | 0.9856 | 0.9978 | 0.9976 | 0.9984 | 0.9979 | 0.9987 |

## 2. Mức cải thiện (Fine-tuned - Zero-shot)
- **Test F1:** `+0.0054`
- **PR-AUC:** `+0.0014`
- **MRR@10:** `+0.0012`
- **Recall@5:** `+0.0005`
