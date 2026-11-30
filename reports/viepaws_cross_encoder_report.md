# Báo cáo Huấn luyện lại & Đánh giá `vinai/phobert-base-v2` Cross-Encoder trên ViePAWS

> **Mô hình:** `vinai/phobert-base-v2` (Cross-Encoder phân loại nhị phân, `max_length = 256`, `truncation = longest_first`, `symmetry_mode = canonical_sort`, tách từ `pyvi`)  
> **Checkpoint:** [artifacts/cross_encoder/best](file:///E:/NLP-4/artifacts/cross_encoder/best) (SHA-256 `fingerprint`: `2996d088807a2ec70d49e3ca932747b84ffa7455287ce6cc7ffee56b657a372a`)  
> **Cấu hình:** [configs/cross_encoder_config.yaml](file:///E:/NLP-4/configs/cross_encoder_config.yaml) · **Dữ liệu số liệu gốc:** [reports/viepaws_eval_results.json](file:///E:/NLP-4/reports/viepaws_eval_results.json)

---

## 1. Tóm tắt Quá trình Huấn luyện lại trên ViePAWS

- **Dữ liệu huấn luyện (`data/ViePAWS`):**
  - `train.json`: **8.860** cặp gốc (`4.412` nhãn `0` / `4.448` nhãn `1`) $\rightarrow$ **17.707** mẫu sau tăng cường đối xứng 2 chiều (`bidirectional_augment: true`, loại bỏ các cặp trùng chuỗi).
  - `dev.json`: **1.106** cặp (`565` nhãn `0` / `541` nhãn `1`).
  - `test.json`: **1.096** cặp (`550` nhãn `0` / `546` nhãn `1`).
- **Siêu tham số huấn luyện:** `4` epoch, `batch_size = 4`, `grad_accum_steps = 8` (batch hiệu dụng `32`), `lr = 2e-5`, `warmup_ratio = 0.1`, `weight_decay = 0.01`, `fp16 = true`, `seed = 42`, bật `gradient_checkpointing` trên GPU `NVIDIA GeForce RTX 3050 Ti Laptop GPU`.

### Tiến trình qua từng Epoch

| Epoch | Train Loss | Dev Accuracy (`τ=0.5`) | Dev Precision | Dev Recall | Dev F1 (`τ=0.5`) | Ghi chú |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `0.4056` | `0.8987` | `0.9214` | `0.8669` | `0.8933` | Lưu best tạm |
| 2 | `0.1306` | `0.9213` | `0.9173` | `0.9224` | `0.9198` | Lưu best tạm |
| **3** | **`0.0612`** | **`0.9268`** | **`0.9228`** | **`0.9279`** | **`0.9253`** | **Checkpoint tốt nhất được chọn** |
| 4 | `0.0316` | `0.9268` | `0.9259` | `0.9242` | `0.9251` | Train loss giảm tiếp nhưng dev F1 bão hòa |

- **Hiệu chỉnh hậu huấn luyện trên `dev`:**
  - **Temperature Scaling:** `T = 2.0984`
  - **Ngưỡng tối ưu F1 trên `dev`:** `threshold = 0.2411` (`dev F1 = 0.9270`)

---

## 2. Kết quả Đánh giá Tổng thể (`dev` & `test`)

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev`** | 1.106 | `92.77%` | `91.53%` | `93.90%` | `92.70%` | `0.9775` | `0.9766` | 508 | 47 | 518 | 33 |
| **`test`** | **1.096** | **`93.16%`** | **`91.24%`** | **`95.42%`** | **`93.29%`** | **`0.9796`** | **`0.9761`** | **521** | **50** | **500** | **25** |

### Hiệu quả của Temperature Scaling (`T = 2.0984`)

| Tập | NLL trước TS $\rightarrow$ sau TS | Brier trước TS $\rightarrow$ sau TS | ECE trước TS $\rightarrow$ sau TS |
| :--- | :---: | :---: | :---: |
| `dev` | `0.3511` $\rightarrow$ **`0.2331`** | `0.0696` $\rightarrow$ **`0.0627`** | `0.0656` $\rightarrow$ **`0.0219`** |
| `test` | `0.2952` $\rightarrow$ **`0.2054`** | `0.0594` $\rightarrow$ **`0.0536`** | `0.0563` $\rightarrow$ **`0.0300`** |

> Temperature Scaling giúp giảm **NLL ~30%** và **ECE ~47%–67%**, giúp xác suất đầu ra phản ánh sát độ tin cậy thực tế hơn.

---

## 3. Phân rã Hiệu năng theo Nhóm Dữ liệu (`type`) trên `test`

ViePAWS chia tập kiểm thử thành 4 nhóm rõ ràng: 1 nhóm đồng nghĩa (`p`, nhãn `1`) và 3 nhóm đối kháng khác nghĩa (`np__*`, nhãn `0`):

| Nhóm (`type`) | Nhãn thật | Tổng mẫu | Số câu đúng | Số câu sai | Tỷ lệ đúng | Điểm trung bình | Trung vị điểm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p` (Paraphrase) | `1` | 546 | **521** | 25 | **`95.42%`** | `0.8972` | `0.9446` |
| `np__context_permutation` | `0` | 179 | **171** | 8 | **`95.53%`** | `0.0829` | `0.0507` |
| `np__action_permutation` | `0` | 179 | **170** | 9 | **`94.97%`** | `0.0903` | `0.0516` |
| `np__role_permutation` | `0` | 192 | **159** | **33** | **`82.81%`** | `0.1872` | `0.0537` |
| **Tổng cộng (`test`)** | — | **1.096** | **1.021** | **75** | **`93.16%`** | — | — |

---

## 4. Phân tích Các Trường hợp Còn Sai (`75 / 1.096` cặp trên `test`)

Tổng cộng mô hình còn sai **75 cặp** (`6.84%`), gồm **50 False Positives** (nhãn thật `0`, mô hình đoán `1`) và **25 False Negatives** (nhãn thật `1`, mô hình đoán `0`).

### 4.1. False Positives — Báo trùng nhầm (`50` cặp)

#### (a) `np__role_permutation` — Hoán đổi vai trò chủ thể / đối tượng (`33 / 50` ca FP = `66%` tổng FP)
Đây là điểm yếu lớn nhất hiện tại (độ chính xác nhóm này chỉ đạt `82.81%`, trong khi 3 nhóm còn lại đều `~95%+`). Nguyên nhân chính:
1. **Đổi thể chủ động $\leftrightarrow$ bị động làm đảo ngược chủ thể và đối tượng trong câu dài:**
   - *(score = `0.9443`, jac = `93.48`)*  
     - **S1:** *"Năm 1998 Horner tiếp tục làm việc ở giải Công thức 3000 và **đã thuyết phục được** Kurt Mollekens..."*  
     - **S2:** *"Năm 1998 Horner tiếp tục làm việc ở giải Công thức 3000 và **đã được thuyết phục bởi** Kurt Mollekens..."*
   - *(score = `0.9404`, jac = `83.72`)*  
     - **S1:** *"...trưởng đoàn bóng đá nước này Kombes Pol Sumardji **bị tấn công** khi trận đấu diễn ra..."*  
     - **S2:** *"...trưởng đoàn bóng đá nước này Kombes Pol Sumardji **đã tấn công** khi trận đấu diễn ra..."*
2. **Hoán đổi cụm danh từ giữa hai vế trong câu ghép hoặc câu dài (> 25 từ):**
   - *(score = `0.9463`, jac = `77.42`)*  
     - **S1:** *"Cốt lõi của thuyết này là làm thỏa mãn và gia tăng tinh thần **cho người lao động** để đạt được năng suất chất lượng **trong công việc**."*  
     - **S2:** *"Cốt lõi của thuyết này là làm thỏa mãn và gia tăng tinh thần **cho công việc** nhằm đạt được năng suất chất lượng **cho người lao động**."*
   - *(score = `0.9440`, jac = `79.17`)*  
     - **S1:** *"Hàng ngàn ngôi nhà **có nguy cơ sụp đổ trong bùn** vào mùa hè, trong khi các ngôi làng phía bắc **bị ngập lụt**."*  
     - **S2:** *"Hàng ngàn ngôi nhà **bị ngập lụt** trong mùa hè, trong khi các ngôi làng phía bắc **có nguy cơ sụp đổ trong bùn**."*
   - *(score = `0.9416`, jac = `83.33`)*  
     - **S1:** *"Peterson tự trả **cho mình** mức lương 100 đô la một tuần và 50 đô la một tuần **cho Gloria**..."*  
     - **S2:** *"Peterson tự trả **cho Gloria** mức lương 100 đô la một tuần và 50 đô la một tuần **cho mình**..."*

#### (b) `np__action_permutation` — Thay đổi động từ / hành động (`9 / 50` ca FP)
Mô hình dễ nhầm khi động từ thay thế nằm trong cùng trường nghĩa hoặc khác biệt sắc thái tinh tế:
- *(score = `0.9446`, jac = `86.36`)*  
  - **S1:** *"Tác phẩm của Tezuka Osamu đã **thu hút** được sự chú ý..."*  
  - **S2:** *"Tác phẩm của Tezuka Osamu đã **gây** được sự chú ý..."*
- *(score = `0.9438`, jac = `86.67`)*  
  - **S1:** *"Hệ thống sông ngòi ... **là** điều kiện thuận lợi cho giao lưu kinh tế..."*  
  - **S2:** *"Hệ thống sông ngòi ... **tạo** điều kiện thuận lợi cho giao lưu kinh tế..."*

#### (c) `np__context_permutation` — Thay đổi ngữ cảnh / giới từ / mốc thời gian (`8 / 50` ca FP)
Lỗi xảy ra khi chỉ đổi một giới từ nhỏ quyết định hướng hoặc mốc thời gian trong câu dài:
- *(score = `0.9430`, jac = `80.00`)*  
  - **S1:** *"Định dạng này sẽ hoạt động **cho đến khi** bán đảo trở lại quyền kiểm soát của Ukraina."*  
  - **S2:** *"Định dạng này sẽ hoạt động **kể từ khi** bán đảo trở lại quyền kiểm soát của Ukraina."*
- *(score = `0.9418`, jac = `91.67`)*  
  - **S1:** *"\"Mississippi\" đã hoạt động liên tục **từ** Chiến tranh Thế giới thứ nhất..."*  
  - **S2:** *"Mississippi đã hoạt động liên tục **đến** Chiến tranh Thế giới thứ nhất..."*

---

### 4.2. False Negatives — Bỏ sót trùng ý (`25` cặp, đều thuộc nhóm `p`)

Mặc dù Recall trên `test` đạt `95.42%`, vẫn còn **25 cặp đồng nghĩa** bị mô hình chấm điểm rất thấp (`0.05 – 0.23`), chủ yếu do:
1. **Quá nhạy cảm với thay đổi dấu câu hoặc một từ chức năng nhỏ** (tác dụng phụ của việc học bài toán đối kháng `np__*`):
   - *(score = `0.0693`, jac = `90.00`)*  
     - **S1:** *"Khi G protein liên kết GTP, chúng ở trạng thái 'bật', **và,** nếu chúng liên kết với GDP, bây giờ chúng là 'tắt'."*  
     - **S2:** *"Khi G protein liên kết GTP, chúng ở trạng thái 'bật', **và** nếu chúng liên kết với GDP, bây giờ chúng là 'tắt'."*
   - *(score = `0.0514`, jac = `84.38`)*  
     - **S1:** *"La Văn Cầu: Nhân vật có thật, **ông** vẫn còn sống và là nhân vật trong game không xuất hiện..."*  
     - **S2:** *"La Văn Cầu: Nhân vật có thật, vẫn còn sống, và là nhân vật trong game, không xuất hiện..."*
2. **Thay thế từ đồng nghĩa ít gặp hoặc bị coi nhầm thành `np__action_permutation`:**
   - *(score = `0.0506`, jac = `87.50`)*  
     - **S1:** *"Sau đó, anh **theo** chuyên ngành văn học tại Đại học bang New York ở Purchase."*  
     - **S2:** *"Sau đó, anh **ấy học** chuyên ngành văn học tại Đại học bang New York ở Purchase."*
   - *(score = `0.0750`, jac = `85.00`)*  
     - **S1:** *"Bùi Quang Thái đã **qua đời** vào lúc 21h30 ngày 17 tháng 6 năm 2019, hưởng thọ 83 tuổi."*  
     - **S2:** *"Bùi Quang Thái đã **mất** vào lúc 21h30 ngày 17 tháng 6 năm 2019, hưởng thọ 83 tuổi."*
   - *(score = `0.0592`, jac = `83.33`)*  
     - **S1:** *"Giữa buổi tiệc, thấy một cỗ quan tài được **chở** vào."*  
     - **S2:** *"Giữa buổi tiệc, thấy một cỗ quan tài được **đưa** vào."*
3. **Lược bỏ một chi tiết phụ hoặc lỗi chính tả/dịch trong dữ liệu gốc:**
   - *(score = `0.0611`, jac = `94.29`)* S1 có cụm *"tại Ấn Độ **trên Jio Cinema** vào ngày 21 tháng 3"*, S2 lược mất *"trên Jio Cinema"*.
   - *(score = `0.0659`, jac = `76.00`)* S1 viết *"gốc **Áo**"*, S2 viết lỗi *"gốc **Ácô**"*.

---

## 5. Phân tích Các Trường hợp Dự đoán Đúng (`1.021 / 1.096` cặp trên `test`)

Mô hình đạt độ chính xác tổng thể **93.16%**, xử lý rất tốt nhiều cặp đối kháng cực khó:

### 5.1. True Negatives — Phân biệt đúng các cặp Khác ý (`500 / 550` = `90.91%`)
Đặc biệt ấn tượng ở các cặp có **độ trùng lặp từ vựng `jac_score = 95%–100%`** (chỉ hoán đổi trật tự từ hoặc thay 1 từ):
- **Hoán đổi chủ ngữ – tân ngữ (`np__role_permutation`, `jac_score = 100%`):**
  - *(score = `0.0504`)* *"Xóa ván cờ trước đi, **Trẫm** lại đánh với **khanh**..."* vs *"...**khanh** lại đánh với **Trẫm**..."*
  - *(score = `0.0513`)* *"**Lưu Bang** lấy **Cận Hấp** làm tướng..."* vs *"**Cận Hấp** lấy **Lưu Bang** làm tướng..."*
  - *(score = `0.0515`)* *"Năm 904, **Đường Ai Đế** bổ nhiệm **Lưu Ẩn**..."* vs *"Năm 904, **Lưu Ẩn** bổ nhiệm **Đường Ai Đế**..."*
  - *(score = `0.0510`)* *"Do đó, **anh** phải đối mặt với **cuộc nổi dậy**..."* vs *"Do đó, **cuộc nổi dậy** phải đối mặt với **anh**..."*
- **Hoán đổi số liệu / mốc năm (`np__context_permutation`, `jac_score = 100%`):**
  - *(score = `0.0918`)* Hoán đổi dân số giữa các năm (`245.000 vào năm 1812; 893.000 vào năm 1851` vs `893.000 vào năm 1812; 245.000 vào năm 1851`).
- **Thay đổi động từ tinh vi (`np__action_permutation`, `jac_score ~ 95%`):**
  - *(score = `0.0510`)* *"Khung hình của video **được đặt** theo tỷ lệ hình vuông..."* vs *"...**được quay** theo tỷ lệ hình vuông..."*
  - *(score = `0.0515`)* *"...bí mật **đón** các giáo sĩ Pháp..."* vs *"...bí mật **đưa** các giáo sĩ Pháp..."*

### 5.2. True Positives — Nhận diện đúng các cặp Trùng ý (`521 / 546` = `95.42%`)
Mô hình nhận diện chính xác dù câu bị đảo cấu trúc mạnh hoặc thay cách diễn đạt (`jac_score` chỉ ~`70%`):
- *(score = `0.9463`, jac = `70.00`)* *"Hoàng đế trở về Roma và đã cho cử hành một lễ khải hoàn **vào năm 233**."* vs *"**Vào năm 233**, Hoàng đế trở về Roma..."*
- *(score = `0.9022`, jac = `70.00`)* *"Trong các thủ tục này **không có mong muốn** bảo vệ thợ nề..."* vs *"Trong các thủ tục này **không nhằm mục đích** bảo vệ thợ nề..."*
- *(score = `0.9439`, jac = `70.27`)* Đảo mệnh đề nguyên nhân – kết quả lên đầu câu trong câu dài (`Keller sau đó bị chỉ trích dữ dội vì...`).

---

## 6. Kết luận & Hướng Cải thiện

1. **Đánh giá chung:** Mô hình `vinai/phobert-base-v2` Cross-Encoder sau khi train lại trên **ViePAWS** đạt hiệu năng cao và ổn định (`Accuracy = 93.16%`, `F1 = 93.29%`, `ROC-AUC = 0.9796`), hiệu chỉnh xác suất tốt (`ECE = 0.0300`).
2. **Nút thắt chính cần xử lý nếu muốn nâng cao hơn nữa:**
   - **66% lỗi False Positive** tập trung ở nhóm **`np__role_permutation`** trong các câu dài, cấu trúc bị động/chủ động hoặc câu ghép nhiều mệnh đề. Có thể cải thiện bằng cách tăng cường dữ liệu hoán đổi vai trò câu dài / chủ động–bị động hoặc kết hợp thêm bước kiểm tra thực thể – vai trò.
   - **Lỗi False Negative** thường xảy ra khi một số cặp đồng nghĩa đơn giản (*qua đời / mất*, *theo / học*, *chở / đưa*) bị mô hình "nghi ngờ quá mức" thành `np__action_permutation`, hoặc quá nhạy với dấu câu. Có thể giảm bớt bằng cách bổ sung các cặp paraphrase biến đổi từ vựng đồng nghĩa tự nhiên (như `ViSP` / `ViQP`) hoặc làm sạch dấu câu khi tiền xử lý.
