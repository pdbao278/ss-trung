# Báo cáo Đánh giá Mô hình (trained)
- **Model:** `artifacts/model/best`
- **Ngưỡng tối ưu (chọn trên Val):** `0.5775`

## 1. Phân loại cặp (Pairwise Classification)

| Split | F1 | Precision | Recall | Accuracy | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.9899 | 0.9882 | 0.9917 | 0.9899 | 0.9973 | 0.9957 |
| Test | 0.9748 | 0.9643 | 0.9856 | 0.9746 | 0.9978 | 0.9976 |

## 2. Truy xuất trùng lặp trên Test (Retrieval)

| Chỉ số | Giá trị |
| :--- | ---: |
| `recall@1` | 0.9979 |
| `recall@5` | 0.9987 |
| `recall@10` | 0.9997 |
| `mrr@10` | 0.9984 |

## 3. Mẫu lỗi tiêu biểu trên Test
### False Positives (Báo trùng nhầm)
- (0.993, `hard_bm25`) "Khối u có trọng lượng là bao nhiêu?" vs "Khối u có trọng lượng bao nhiêu?"
- (0.987, `hard_bm25`) "Khối lượng của khối u là bao nhiêu?" vs "Khối lượng của khối u bao nhiêu?"
- (0.953, `hard_bm25`) "Khối u nặng bao nhiêu?" vs "Khối u có trọng lượng là bao nhiêu?"
- (0.918, `hard_bm25`) "Khối lượng của khối u là bao nhiêu?" vs "Khối u có khối lượng bao nhiêu?"
- (0.901, `hard_bm25`) "Chất gì có nhiều trong quả thanh long?" vs "Các khoáng chất có trong thanh long là gì?"

### False Negatives (Bỏ sót trùng)
- (0.201) "Sứa gồm những loại nào?" vs "Động vật sức gồm những loài nào?"
- (0.201) "Sứa gồm có những loại nào?" vs "Động vật sức gồm những loài nào?"
- (0.213) "Sứa gồm loại nào?" vs "Động vật sức gồm những loài nào?"
- (0.225) "Chương trình giúp phát hiện sớm và theo dõi điều gì?" vs "Người khám có được điều kiện thuận lợi gì từ chương trình?"
- (0.229) "Chương trình giúp phát hiện sớm và theo dõi điều gì?" vs "Chương trình tạo điều kiện thuận lời gì cho người khám?"
