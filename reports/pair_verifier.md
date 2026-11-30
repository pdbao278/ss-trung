# Xác minh cặp câu hỏi khó

Các cặp tiếng Việt được biên soạn cho lần thử này. Tập ví dụ được giữ riêng.
Kết quả chỉ mô tả tập thử nhỏ. Ngưỡng SBERT lấy từ validation ViQP.
Ngưỡng bộ xác minh lấy từ validation của tập cặp khó.

- Số cặp train / validation / test: 78 / 24 / 30
- Ngưỡng SBERT / bộ xác minh: 0.5775 / 0.3667

| Nhóm | SBERT báo trùng nhầm | Xác minh báo trùng nhầm | SBERT tìm đúng cặp trùng | Xác minh tìm đúng cặp trùng | F1 SBERT | F1 xác minh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 14/15 | 7/15 | 15/15 | 13/15 | 0.6818 | 0.7429 |
| condition | 2/2 | 2/2 | 2/2 | 2/2 | 0.6667 | 0.6667 |
| negation | 4/4 | 1/4 | 4/4 | 2/4 | 0.6667 | 0.5714 |
| quantity | 3/3 | 0/3 | 3/3 | 3/3 | 0.6667 | 1.0000 |
| scope | 1/2 | 2/2 | 2/2 | 2/2 | 0.8000 | 0.6667 |
| time | 4/4 | 2/4 | 4/4 | 4/4 | 0.6667 | 0.8000 |

## Cặp ví dụ

| Câu 1 | Câu 2 | Nhãn mong đợi | SBERT | Xác minh |
| --- | --- | --- | ---: | ---: |
| Tôi muốn đi chơi | Tôi không thể không muốn đi chơi... | Trùng | 0.6942 trùng | 0.8926 trùng |
| Tôi muốn đi chơi | Tôi không muốn đi chơi | Khác | 0.7446 trùng | 0.0465 khác |
| Cần nộp hồ sơ trước ngày 15? | Hạn nộp hồ sơ là hết ngày 14? | Trùng | 0.6719 trùng | 0.2622 khác |
| Cần nộp hồ sơ trước ngày 15? | Cần nộp hồ sơ sau ngày 15? | Khác | 0.9546 trùng | 0.0382 khác |
| Thư viện mở cửa mấy giờ? | Mấy giờ thư viện bắt đầu mở cửa? | Trùng | 0.9086 trùng | 0.5803 trùng |
| Thư viện mở cửa mấy giờ? | Thư viện đóng cửa mấy giờ? | Khác | 0.8733 trùng | 0.5060 trùng |
