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

## 3. Đánh chỉ mục FAISS & Benchmark Độ trễ Suy luận (GPU)
- **Kho chỉ mục (`artifacts/faiss_index/`):** `13,391` câu hỏi (`dim = 768`, `IndexFlatIP` trên vector chuẩn hóa L2), khớp 100% số dòng của `data/processed/corpus.parquet`.
- **Thiết bị đo:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`cuda:0`), model `artifacts/model/best`, ngưỡng mặc định `0.5775`.
- **Phương pháp đo:** Gọi trực tiếp `DuplicateDetector.search_duplicates(query, top_k=10)` trên 50 truy vấn từ `test_pairs.parquet` sau 5 lượt warmup (`torch.cuda.synchronize()` trước và sau mỗi lượt; không bao gồm overhead HTTP).
- **Kết quả độ trễ:** `mean = 17.07 ms`, `p50 = 15.49 ms`, `p95 = 22.70 ms`, `max = 25.25 ms` (đạt mục tiêu `< 50 ms` trên GPU).

## 4. Tóm tắt Phân tích lỗi (từ `eval_trained.md`)
- **False Positives:** Chủ yếu rơi vào các cặp `hard_bm25` gần nhau về mặt từ vựng nhưng khác sắc thái/điều kiện cụ thể (ví dụ độ tuổi dậy thì vs trưởng thành, khoáng chất vs chất nhiều nhất).
- **False Negatives:** Tập trung ở các câu paraphrase dùng từ đồng nghĩa ít giao thoa bề mặt hoặc sai chính tả trong dữ liệu gốc (ví dụ `"Sứa"` vs `"Động vật sức"`, `"vòm họng"` vs `"vòng họng"`).

