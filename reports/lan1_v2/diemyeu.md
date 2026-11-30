# Điểm yếu của Mô hình Lần 1 (`lan1_v2`) khi Kiểm tra trên `hard_pairs.json`

> **Mô hình kiểm thử:** `vinai/phobert-base-v2` Cross-Encoder (`lan1_v2`)  
> **Checkpoint:** [artifacts/cross_encoder/lan1_v2/best](file:///e:/NLP-4/artifacts/cross_encoder/lan1_v2/best) · **Cấu hình:** [cross_encoder_v2_config.yaml](file:///e:/NLP-4/configs/cross_encoder_v2_config.yaml)  
> **Bộ dữ liệu kiểm thử:** [data/hard_pairs.json](file:///e:/NLP-4/data/hard_pairs.json) (`69` bộ 3 = **`138` cặp câu**)  
> **Ngưỡng suy luận mặc định:** `0.4269` (đối chiếu thêm ngưỡng `0.5000`)

---

## 1. Tóm tắt Kết quả Tổng thể

Mặc dù `lan1_v2` đạt **`93.89%`** Accuracy (`94.01%` F1) trên tập `ViePAWS test` ([viepaws_v2_cross_encoder_report.md](file:///e:/NLP-4/reports/lan1_v2/viepaws_v2_cross_encoder_report.md)), khi kiểm thử trên các câu ngắn đời thường giàu bẫy suy luận logic trong [hard_pairs.json](file:///e:/NLP-4/data/hard_pairs.json), hiệu năng giảm mạnh xuống còn **`75.36%`**:

| Chỉ số | Ngưỡng `0.4269` | Ngưỡng `0.5000` |
| :--- | :---: | :---: |
| **Tổng đúng / Tổng cặp** | **`104 / 138` (`75.36%`)** | `103 / 138` (`74.64%`) |
| **Tổng số lỗi** | **`34` lỗi** | `35` lỗi |

### Kết quả theo Tập (`split`)

| Tập | Tổng cặp | Đúng (`@0.4269`) | Đúng (`@0.5000`) |
| :--- | :---: | :---: | :---: |
| `train` | 78 | `61 / 78` (`78.21%`) | `62 / 78` (`79.49%`) |
| `validation` | 24 | `15 / 24` (`62.50%`) | `14 / 24` (`58.33%`) |
| `test` | 30 | `23 / 30` (`76.67%`) | `22 / 30` (`73.33%`) |
| `examples` | 6 | `5 / 6` (`83.33%`) | `5 / 6` (`83.33%`) |

### Kết quả theo Nhóm Bẫy (`category`)

| Nhóm bẫy | Tổng cặp | Đúng (`@0.4269`) | Số lỗi (`@0.4269`) | Đúng (`@0.5000`) | Mức độ yếu |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`time`** | 32 | **`21 / 32` (`65.62%`)** | **11** | `21 / 32` (`65.62%`) | Yếu nhất |
| **`negation`** | 44 | **`31 / 44` (`70.45%`)** | **13** | `30 / 44` (`68.18%`) | Yếu thứ hai (nhiều lỗi nhất) |
| **`quantity`** | 22 | `18 / 22` (`81.82%`) | 4 | `17 / 22` (`77.27%`) | Trung bình |
| **`condition`** | 20 | `17 / 20` (`85.00%`) | 3 | `18 / 20` (`90.00%`) | Khá |
| **`scope`** | 20 | `17 / 20` (`85.00%`) | 3 | `17 / 20` (`85.00%`) | Khá |

---

## 2. Phân tích Các Điểm yếu Cốt lõi

1. **Hổng suy luận Phủ định & Phủ định kép (`negation`: `31/44` = `70.45%`, sai `13` cặp):**
   - **Bị lừa bởi phủ định kép (FP):** Khi câu 1 dùng phủ định kép (*"không thể không ..."*) và câu 2 dùng phủ định đơn (*"không hề ..."* / *"không ..."*), mô hình có xu hướng bắt mặt chữ *"không"* ở cả hai vế và chấm điểm rất cao (`0.81–0.89`), dù nghĩa hoàn toàn trái ngược.
   - **Lọt cả phủ định đơn trực diện (FP):** Ví dụ *"Có thể hủy lịch cắt tóc."* vs *"Không thể hủy lịch cắt tóc."* bị chấm tới **`0.8904`**.
   - **Không quy đổi được phủ định ↔ khẳng định tương đương (FN):** Rất hay bỏ sót (chấm `0.08–0.29`) khi một vế dùng *"không thể bỏ qua / không được dùng / chưa được duyệt / không cần / không bán mang về"* và vế kia diễn đạt tương đương theo hướng khẳng định hoặc từ đồng nghĩa như *"bắt buộc / cấm / chờ phê duyệt / chỉ phục vụ tại chỗ"*.
2. **Yếu phép quy đổi Mốc thời gian & Giới từ (`time`: `21/32` = `65.62%`, sai `11` cặp):**
   - Không suy luận được quan hệ lịch/giờ tương đương (*"trước ngày 8"* ↔ *"hết ngày 7"*, *"trước 11 giờ"* ↔ *"chưa đến 11 giờ"*, *"tới 19 giờ"* ↔ *"kết thúc lúc 19 giờ"*), chấm cực thấp `0.06–0.12`.
   - Dễ nhầm cặp đối lập *"từ 6 giờ"* vs *"đến 6 giờ"* (`0.8879`) hoặc *"muộn nhất vào thứ Sáu"* vs *"chỉ bắt đầu từ thứ Sáu"* (`0.6107`).
3. **Yếu quy đổi Số ↔ Chữ & Từ khóa định lượng (`quantity`: `18/22` = `81.82%`, sai `4` cặp):**
   - Chấm rất thấp khi đổi chữ số sang chữ viết (*"5 kg"* ↔ *"năm ki-lô-gam"* chỉ đạt `0.0701`; *"7"* ↔ *"bảy"* đạt `0.0557`).
   - Dễ nhầm *"tối đa 4"* vs *"ít nhất 4"* (`0.8688`).
4. **Nhạy cảm yếu với Điều kiện ngoại lệ & Phạm vi câu hỏi (`condition` & `scope`: mỗi nhóm sai `3/20`):**
   - Bỏ qua các cụm nhượng bộ phủ định điều kiện như *"ngay cả khi mất hóa đơn"* (`0.4285`), *"dù không đỗ"* (`0.5753`), *"dù không có phiếu mua hàng"* (`0.5472`).
   - Nhầm giữa hỏi **thời gian** và **chi phí** khi cùng bối cảnh (*"Mất bao lâu để giặt áo khoác?"* vs *"Giặt áo khoác mất bao nhiêu tiền?"* đạt `0.8862`).

---

## 3. Danh sách Toàn bộ `34` Cặp Bị Sai (tại ngưỡng `0.4269`)

### 3.1. Nhóm `negation` (`13` cặp sai / `44` cặp)

| Tập | Nhãn đúng | Điểm (`score`) | Câu A | Câu B |
| :--- | :---: | :---: | :--- | :--- |
| `train` | `0` | **`0.8135`** | Tôi không thể không lo cho em bé. | Tôi không hề lo cho em bé. |
| `validation` | `0` | **`0.8904`** | Có thể hủy lịch cắt tóc. | Không thể hủy lịch cắt tóc. |
| `validation` | `0` | **`0.8916`** | Không thể không chú ý đến tiếng chuông. | Tôi không chú ý đến tiếng chuông. |
| `train` | `1` | `0.0872` | Phòng tập cho phép mang thú cưng vào. | Được đưa vật nuôi vào phòng tập. |
| `train` | `1` | `0.1105` | Tôi không thể bỏ qua thông báo này. | Thông báo này bắt buộc phải được xem. |
| `train` | `1` | `0.1946` | Không được dùng bếp trong ký túc xá. | Ký túc xá cấm sử dụng bếp. |
| `train` | `1` | `0.1395` | Chưa thanh toán thì không được nhận hàng. | Phải trả tiền rồi mới được lấy hàng. |
| `train` | `1` | `0.1534` | Khách không cần xuất trình vé. | Khách được vào mà không phải đưa vé. |
| `train` | `1` | `0.2924` | Bài kiểm tra không giới hạn thời gian. | Có thể làm bài trong thời gian tùy ý. |
| `train` | `1` | `0.2088` | Tôi phải bật cười khi nghe câu đó. | Tôi không thể không bật cười khi nghe câu đó. |
| `validation` | `1` | `0.0869` | Quán cà phê không bán mang về. | Quán cà phê chỉ phục vụ tại chỗ. |
| `test` | `1` | `0.1441` | Phiếu đăng ký chưa được duyệt. | Phiếu đăng ký vẫn đang chờ phê duyệt. |
| `test` | `1` | `0.2038` | Rạp cấm mang đồ ăn bên ngoài vào. | Không được đem thức ăn mua bên ngoài vào rạp. |

### 3.2. Nhóm `time` (`11` cặp sai / `32` cặp)

| Tập | Nhãn đúng | Điểm (`score`) | Câu A | Câu B |
| :--- | :---: | :---: | :--- | :--- |
| `train` | `0` | **`0.6107`** | Đổi vé muộn nhất vào thứ Sáu. | Chỉ bắt đầu đổi vé từ thứ Sáu. |
| `validation` | `0` | **`0.8879`** | Đưa đồ lên xe từ 6 giờ. | Chỉ đưa đồ lên xe đến 6 giờ. |
| `test` | `0` | **`0.5523`** | Phòng vé bán vé tới 19 giờ. | Phòng vé bắt đầu bán vé từ 19 giờ. |
| `train` | `1` | `0.0749` | Đăng ký khám trước ngày 8. | Hạn đăng ký khám là hết ngày 7. |
| `train` | `1` | `0.1095` | Bắt đầu nấu sau 17 giờ. | Chỉ nấu khi đã qua 17 giờ. |
| `train` | `1` | `0.2123` | Đưa xe đi bảo dưỡng sau chuyến đi. | Đi xong mới đưa xe đi bảo dưỡng. |
| `train` | `1` | `0.0653` | Nhận thẻ trước khi khai giảng. | Lấy thẻ trong thời gian chưa khai giảng. |
| `validation` | `1` | `0.0680` | Gửi báo cáo trước 11 giờ. | Nộp báo cáo khi chưa đến 11 giờ. |
| `test` | `1` | `0.0731` | Nhận áo đồng phục trước ngày 22. | Hạn nhận đồng phục là hết ngày 21. |
| `test` | `1` | `0.1182` | Phòng vé bán vé tới 19 giờ. | Phòng vé kết thúc việc bán vé lúc 19 giờ. |
| `examples` | `1` | `0.0951` | Cần nộp hồ sơ trước ngày 15? | Hạn nộp hồ sơ là hết ngày 14? |

### 3.3. Nhóm `quantity` (`4` cặp sai / `22` cặp)

| Tập | Nhãn đúng | Điểm (`score`) | Câu A | Câu B |
| :--- | :---: | :---: | :--- | :--- |
| `validation` | `0` | **`0.8688`** | Giới hạn mỗi người 4 cuốn sách. | Mỗi người phải lấy ít nhất 4 cuốn sách. |
| `train` | `1` | `0.2946` | Chỉ nhận trẻ từ 9 tuổi trở lên. | Trẻ ít nhất 9 tuổi mới được đăng ký. |
| `test` | `1` | `0.0701` | Túi được chứa tối đa 5 kg gạo. | Túi chứa được nhiều nhất năm ki-lô-gam gạo. |
| `test` | `1` | `0.0557` | Đặt 7 hộp bút cho lớp. | Hãy mua bảy hộp bút cho lớp. |

### 3.4. Nhóm `condition` (`3` cặp sai / `20` cặp)

| Tập | Nhãn đúng | Điểm (`score`) | Câu A | Câu B |
| :--- | :---: | :---: | :--- | :--- |
| `train` | `0` | **`0.4285`** | Được hoàn tiền nếu đã giữ hóa đơn. | Được hoàn tiền ngay cả khi mất hóa đơn. |
| `train` | `0` | **`0.5753`** | Cấp chứng chỉ nếu đã đỗ kỳ thi. | Cấp chứng chỉ nếu đã dự thi, dù không đỗ. |
| `validation` | `0` | **`0.5472`** | Chỉ bảo hành khi có phiếu mua hàng. | Có thể bảo hành dù không có phiếu mua hàng. |

### 3.5. Nhóm `scope` (`3` cặp sai / `20` cặp)

| Tập | Nhãn đúng | Điểm (`score`) | Câu A | Câu B |
| :--- | :---: | :---: | :--- | :--- |
| `train` | `0` | **`0.8862`** | Mất bao lâu để giặt áo khoác? | Giặt áo khoác mất bao nhiêu tiền? |
| `validation` | `0` | **`0.8547`** | Tiền thuê sân mỗi giờ là bao nhiêu? | Có thể thuê sân trong bao nhiêu giờ? |
| `validation` | `1` | `0.3471` | Tiền thuê sân mỗi giờ là bao nhiêu? | Thuê sân một tiếng tốn bao nhiêu tiền? |

---

## 4. Kết luận & Hàm ý cho Lần 2

1. Mô hình `lan1_v2` mới chỉ học trên văn phong Wikipedia (`ViePAWS`), nên khi gặp câu ngắn đời thường giàu bẫy logic ở [hard_pairs.json](file:///e:/NLP-4/data/hard_pairs.json), tỷ lệ đúng tụt từ **`93.89%`** xuống **`75.36%`**.
2. Chạy Lần 2 với `data/lan2` (`ViePAWS` + `ViANLI_negation`) sẽ giúp vá trực tiếp phần **bẫy phủ định / phủ định kép** (nhưng lưu ý `ViANLI_negation` chỉ toàn nhãn `0`, chưa giải quyết các cặp đồng nghĩa quy đổi `exp = 1` ở `time`, `quantity`, hay phủ định ↔ khẳng định tương đương).
3. Muốn cải thiện cả các lỗi quy đổi câu ngắn (`time`, `quantity`, `negation` nhãn `1`, `scope` câu hỏi), cần bổ sung thêm dữ liệu câu hỏi/paraphrase đời thường giàu suy luận hoặc đưa tập `hard_pairs` (phần `train`/`validation`) vào huấn luyện/đánh giá riêng biệt.
