# Báo cáo Đánh giá Mô hình (zero-shot)
- **Model:** `bkai-foundation-models/vietnamese-bi-encoder`
- **Ngưỡng tối ưu (chọn trên Val):** `0.5467`

## 1. Phân loại cặp (Pairwise Classification)

| Split | F1 | Precision | Recall | Accuracy | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.9871 | 0.9831 | 0.9912 | 0.9871 | 0.9969 | 0.9946 |
| Test | 0.9694 | 0.9562 | 0.9830 | 0.9690 | 0.9964 | 0.9961 |

## 2. Truy xuất trùng lặp trên Test (Retrieval)

| Chỉ số | Giá trị |
| :--- | ---: |
| `recall@1` | 0.9960 |
| `recall@5` | 0.9981 |
| `recall@10` | 0.9997 |
| `mrr@10` | 0.9971 |

## 3. Mẫu lỗi tiêu biểu trên Test
### False Positives (Báo trùng nhầm)
- (0.994, `hard_bm25`) "Khối u có trọng lượng là bao nhiêu?" vs "Khối u có trọng lượng bao nhiêu?"
- (0.989, `hard_bm25`) "Khối lượng của khối u là bao nhiêu?" vs "Khối lượng của khối u bao nhiêu?"
- (0.953, `hard_bm25`) "Khối u nặng bao nhiêu?" vs "Khối u có trọng lượng là bao nhiêu?"
- (0.869, `hard_bm25`) "Người bị nhiễm phổi chuột có tình trạng như thế nào?" vs "Nguyên do bị nhiễm phổi chuột là gì?"
- (0.830, `hard_bm25`) "Sau ca mổ tình hình của bệnh nhân ra sao?" vs "Tình trạng bệnh nhân ra sao sau một tuần kể từ khi ca mổ được tiến hành?"

### False Negatives (Bỏ sót trùng)
- (0.182) "Chương trình giúp phát hiện sớm và theo dõi điều gì?" vs "Người khám có được điều kiện thuận lợi gì từ chương trình?"
- (0.189) "Nguyên do bị nhiễm phổi chuột là gì?" vs "Nguyên do phổ biến khiến cho ta bị nhiễm angiostrongyliasis là gì?"
- (0.191) "Nguyên nhân phổ biến khiến ta bị nhiễm angiostrongyliasis là gì?" vs "Nguyên do bị nhiễm phổi chuột là gì?"
- (0.199) "Sứa gồm có những loại nào?" vs "Động vật sức gồm những loài nào?"
- (0.201) "Nguyên do bị nhiễm phổi chuột là gì?" vs "Nguyên do phổ biến khiến ta bị nhiễm angiostrongyliasis là gì?"
