# Báo cáo Huấn luyện lại Lần 1 (v2) & Đánh giá `vinai/phobert-base-v2` Cross-Encoder trên ViePAWS

> **Mô hình:** `vinai/phobert-base-v2` (Cross-Encoder, `max_length = 256`, `truncation = longest_first`, `symmetry_mode = bidirectional_avg`, tách từ `pyvi`)  
> **Checkpoint:** [artifacts/cross_encoder/lan1_v2/best](file:///e:/NLP-4/artifacts/cross_encoder/lan1_v2/best) (`fingerprint`: `b6d81dd1db0054e72be88a8da2ca40652d0bbc3218f874c96f18b5feb2000c3d`)  
> **Cấu hình:** [cross_encoder_v2_config.yaml](file:///e:/NLP-4/configs/cross_encoder_v2_config.yaml) · **Script:** [train_cross_encoder_v2.py](file:///e:/NLP-4/src/train_cross_encoder_v2.py)  
> **Dữ liệu số liệu gốc:** [train_summary.json](file:///e:/NLP-4/reports/lan1_v2/train_summary.json) · [viepaws_v2_eval_results.json](file:///e:/NLP-4/reports/lan1_v2/viepaws_v2_eval_results.json)

---

## 1. Tóm tắt Quá trình Huấn luyện (v2)

- **Dữ liệu (`data/lan1`, bộ ViePAWS):**
  - `train`: **17.707** mẫu (tăng cường 2 chiều `bidirectional_augment: true`).
  - `dev`: **1.106** cặp (`565` nhãn `0` / `541` nhãn `1`).
  - `test`: **1.096** cặp (`550` nhãn `0` / `546` nhãn `1`).
- **Điểm cải tiến cấu hình so với lần 1 cũ (v1):**
  - `symmetry_mode`: chuyển từ `canonical_sort` sang **`bidirectional_avg`** (trung bình xác suất 2 chiều `(A, B)` và `(B, A)`).
  - `label_smoothing = 0.05` (giảm tự tin thái quá của logits).
  - `type_loss_weights`: tăng trọng số loss lên **`1.4`** cho nhóm yếu nhất `np__role_permutation`.
  - Chọn checkpoint theo **`roc_auc`** trên `dev` với tần suất **`eval_per_epoch = 2`** (`step = 2214` và `4427`).
  - Giới hạn tìm ngưỡng tối ưu F1 trên `dev` trong khoảng **`[0.35, 0.65]`** (tránh tụt ngưỡng quá thấp gây tăng False Positive).
- **Siêu tham số & Thời gian chạy (`cuda`, `fp16 = true`, `gradient_checkpointing = true`):**
  - `4` epoch (`4.427` batches/epoch, `batch_size = 4`, `grad_accum_steps = 8`, `lr = 2e-5`, `warmup_ratio = 0.1`, `weight_decay = 0.01`, `seed = 42`).
  - Tổng thời gian huấn luyện: **1.779,22 giây (~29,7 phút)** (`Epoch 1`: `414,1s`, `Epoch 2`: `466,4s`, `Epoch 3`: `444,4s`, `Epoch 4`: `444,6s`).
  - Thời gian hiệu chuẩn & đánh giá: **12,2 giây**.

### Tiến trình qua các mốc Đánh giá trên `dev`

| Mốc đánh giá | Epoch | Train Loss | Dev Acc (`τ=0.5`) | Dev F1 (`τ=0.5`) | Dev Precision | Dev Recall | Dev ROC-AUC | Dev PR-AUC | Dev NLL (raw) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ep1_step2214` | 0.5 | `0.5825` | `0.8535` | `0.8497` | `0.8529` | `0.8466` | `0.9326` | `0.9270` | `0.3531` | Best tạm |
| `ep1_step4427` | 1.0 | `0.4486` | `0.9168` | `0.9135` | `0.9293` | `0.8983` | `0.9748` | `0.9708` | `0.2276` | Best tạm |
| `ep2_step2214` | 1.5 | `0.2179` | `0.9159` | `0.9120` | `0.9341` | `0.8909` | `0.9743` | `0.9734` | `0.2507` | — |
| `ep2_step4427` | 2.0 | `0.2086` | `0.9177` | `0.9164` | `0.9106` | `0.9224` | `0.9756` | `0.9711` | `0.2370` | Best tạm |
| `ep3_step2214` | 2.5 | `0.1568` | `0.9250` | `0.9236` | `0.9194` | `0.9279` | `0.9738` | `0.9742` | `0.2622` | — |
| **`ep3_step4427`** | **3.0** | **`0.1559`** | **`0.9259`** | **`0.9256`** | **`0.9091`** | **`0.9427`** | **`0.9809`** | **`0.9791`** | **`0.2438`** | **Checkpoint tốt nhất (`ROC-AUC`)** |
| `ep4_step2214` | 3.5 | `0.1350` | `0.9286` | `0.9271` | `0.9262` | `0.9279` | `0.9779` | `0.9761` | `0.2496` | — |
| `ep4_step4427` | 4.0 | `0.1345` | `0.9259` | `0.9245` | `0.9211` | `0.9279` | `0.9776` | `0.9758` | `0.2526` | — |

![Diễn biến huấn luyện qua các mốc đánh giá (v2)](charts/01_training_curves.png)

- **Hiệu chỉnh hậu huấn luyện trên `dev`:**
  - **Temperature Scaling:** `T = 1.2691` (thấp hơn nhiều so với `2.0984` ở v1 nhờ có `label_smoothing = 0.05`).
  - **Ngưỡng tối ưu F1 có giới hạn trên `dev`:** `threshold = 0.4269` (`dev F1 = 0.9268`).

---

## 2. Kết quả Đánh giá Tổng thể (`dev` & `test`)

| Tập dữ liệu & Ngưỡng | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | TN | FN | Tổng lỗi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev` (`thr = 0.4269`)** | 1.106 | `92.68%` | `90.64%` | `94.82%` | `92.68%` | `0.9809` | `0.9791` | 513 | 53 | 512 | 28 | 81 |
| **`test` (`thr = 0.4269`)** | **1.096** | **`93.89%`** | **`91.80%`** | **`96.34%`** | **`94.01%`** | **`0.9813`** | **`0.9808`** | **526** | **47** | **503** | **20** | **67** |
| **`test` (`thr = 0.5000`)** | **1.096** | **`94.07%`** | **`92.12%`** | **`96.34%`** | **`94.18%`** | **`0.9813`** | **`0.9808`** | **526** | **45** | **505** | **20** | **65** |

### Hiệu quả Temperature Scaling (`T = 1.2691`)

| Tập | NLL (trước → sau TS) | Brier (trước → sau TS) | ECE (trước → sau TS) |
| :--- | :---: | :---: | :---: |
| `dev` | `0.2438` → **`0.2321`** | `0.0648` → **`0.0627`** | `0.0406` → **`0.0314`** |
| `test` | `0.1903` → **`0.1892`** | `0.0491` → **`0.0482`** | `0.0285` → `0.0315` |

![Ma trận nhầm lẫn và hiệu quả Temperature Scaling (v2)](charts/02_eval_confusion_calibration.png)

### Kiểm tra rò rỉ dữ liệu (`seen` vs `unseen` trên `test` tại `thr = 0.4269`)

| Nhóm câu trên `test` | Số mẫu | Accuracy | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| `unseen` (chưa xuất hiện trong train) | 597 | **`94.81%`** | **`94.68%`** | `0.9777` |
| `seen` (có câu trùng với tập train) | 499 | `92.79%` | `93.28%` | `0.9840` |

> Hiệu năng trên nhóm `unseen` cao hơn `seen` (`94.81%` vs `92.79%`), cho thấy mô hình tổng quát hóa tốt và không bị học vẹt.

---

## 3. So sánh Trực tiếp v2 với v1 trên Tập `test` (`1.096` mẫu)

| Chỉ số | v1 (`canonical_sort`, `thr=0.2411`) | v2 (`bidirectional_avg`, `thr=0.4269`) | v2 (`bidirectional_avg`, `thr=0.5000`) | Chênh lệch (v2@0.4269 vs v1) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | `93.16%` | **`93.89%`** | **`94.07%`** | **+0,73 điểm %** |
| **Precision** | `91.24%` | **`91.80%`** | **`92.12%`** | **+0,56 điểm %** |
| **Recall** | `95.42%` | **`96.34%`** | **`96.34%`** | **+0,92 điểm %** |
| **F1-score** | `93.29%` | **`94.01%`** | **`94.18%`** | **+0,72 điểm %** |
| **ROC-AUC** | `0.9796` | **`0.9813`** | **`0.9813`** | **+0,0017** |
| **PR-AUC** | `0.9761` | **`0.9808`** | **`0.9808`** | **+0,0047** |
| **NLL (sau TS)** | `0.2054` | **`0.1892`** | **`0.1892`** | **-0,0162** |
| **Brier (sau TS)** | `0.0536` | **`0.0482`** | **`0.0482`** | **-0,0054** |
| **Tổng số lỗi (`FP + FN`)** | `75` (`50 FP + 25 FN`) | **`67`** (`47 FP + 20 FN`) | **`65`** (`45 FP + 20 FN`) | **Giảm 8 lỗi** (giảm 10 lỗi ở `0.5`) |

![So sánh hiệu năng tổng thể và theo nhóm trên Test: v1 vs v2](charts/04_v1_vs_v2_comparison.png)

---

## 4. Phân rã Hiệu năng theo Nhóm Dữ liệu (`type`) trên `test`

| Nhóm (`type`) | Nhãn thật | Tổng | v1 Đúng (%) | v2@`0.4269` Đúng / Sai (%) | v2@`0.5000` Đúng / Sai (%) | Thay đổi (v2@0.4269 vs v1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p` (Paraphrase) | `1` | 546 | `521` (`95.42%`) | **`526 / 20` (`96.34%`)** | **`526 / 20` (`96.34%`)** | **+5 đúng** (`-5 FN`) |
| `np__context_permutation` | `0` | 179 | `171` (`95.53%`) | `170 / 9` (`94.97%`) | `171 / 8` (`95.53%`) | -1 đúng (`0` ở `0.5`) |
| `np__action_permutation` | `0` | 179 | `170` (`94.97%`) | `166 / 13` (`92.74%`) | `166 / 13` (`92.74%`) | -4 đúng |
| `np__role_permutation` | `0` | 192 | `159` (`82.81%`) | **`167 / 25` (`86.98%`)** | **`168 / 24` (`87.50%`)** | **+8 đúng** (`+9` ở `0.5`) |
| **Tổng cộng (`test`)** | — | **1.096** | **1.021 (`93.16%`)** | **1.029 (`93.89%`)** | **1.031 (`94.07%`)** | **+8 đúng** (`+10` ở `0.5`) |

![Độ chính xác theo nhóm dữ liệu và cơ cấu 67 lỗi trên Test (v2)](charts/03_type_breakdown_and_errors.png)

### Nhận xét phân rã nhóm
- Nhóm mục tiêu **`np__role_permutation`** cải thiện rõ rệt nhất: từ `82.81%` (sai `33`) lên **`86.98%`** (sai `25`) ở ngưỡng `0.4269` và **`87.50%`** (sai `24`) ở ngưỡng `0.5000`.
- Nhóm **`p`** (paraphrase) cũng tăng mạnh từ `95.42%` lên **`96.34%`** (giảm `5` lỗi bỏ sót FN).
- Đánh đổi nhẹ ở **`np__action_permutation`**: giảm `4` mẫu đúng (`94.97%` → `92.74%`).

---

## 5. Phân tích Các Trường hợp Còn Sai (`67 / 1.096` cặp ở ngưỡng `0.4269`)

- **47 False Positives (báo trùng nhầm):**
  - `np__role_permutation`: **25 ca** (`53,2%` tổng FP) — chủ yếu vẫn là câu dài đảo thể chủ động ↔ bị động (*"đã thuyết phục được" ↔ "đã được thuyết phục bởi"*, *"được phát hiện ... bởi" ↔ "đã phát hiện"*) hoặc hoán đổi cụm danh từ giữa hai vế (*"ngôi nhà ... sụp đổ / ngôi làng ... ngập lụt"*).
  - `np__action_permutation`: **13 ca** (`27,7%` tổng FP).
  - `np__context_permutation`: **9 ca** (`19,1%` tổng FP) — thay đổi cụm thời gian/giới từ tinh vi (*"Sau một thời gian" ↔ "Trong một thời gian"*, *"từ trước đến nay" ↔ "trước đây"*).
- **20 False Negatives (bỏ sót trùng ý, đều thuộc nhóm `p`):**
  - Nhạy cảm với dấu phẩy hoặc đại từ nhân xưng nhỏ (*"ông vẫn còn sống và..." ↔ "vẫn còn sống, và..."*).
  - Từ đồng nghĩa hoặc diễn đạt lại ngắn (*"theo chuyên ngành" ↔ "ấy học chuyên ngành"*), hoặc lỗi đánh máy trong dữ liệu gốc (*"gốc Áo" ↔ "gốc Ácô"*).

### 5.1. Ví dụ False Positives — Báo trùng nhầm (`47` ca)

- **`np__role_permutation` (`25` ca):**
  - *(score = `0.9485`, đảo chủ động ↔ bị động)*
    - **S1:** *"Lần đầu tiên, tất cả 182 trận đấu của V.League 2017 **sẽ được truyền hình trực tiếp trên** các kênh truyền hình VTV, Bóng đá TV, Thể thao TV, HTV và BTV và trên kênh YouTube VPF Media."*
    - **S2:** *"Lần đầu tiên, tất cả 182 trận đấu của V.League 2017 **sẽ truyền hình trực tiếp** các kênh VTV, Bóng đá TV, Thể thao TV, HTV, BTV và trên kênh YouTube VPF Media."*
  - *(score = `0.9477`, tráo vị trí sự kiện giữa hai vế)*
    - **S1:** *"Hàng ngàn ngôi nhà **có nguy cơ sụp đổ trong bùn** vào mùa hè, trong khi các ngôi làng phía bắc **bị ngập lụt**."*
    - **S2:** *"Hàng ngàn ngôi nhà **bị ngập lụt** trong mùa hè, trong khi các ngôi làng phía bắc **có nguy cơ sụp đổ trong bùn**."*
  - *(score = `0.9473`, đảo đối tượng thụ hưởng)*
    - **S1:** *"Cốt lõi của thuyết này là làm thỏa mãn và gia tăng tinh thần **cho người lao động** để đạt được năng suất chất lượng **trong công việc**."*
    - **S2:** *"Cốt lõi của thuyết này là làm thỏa mãn và gia tăng tinh thần **cho công việc** nhằm đạt được năng suất chất lượng **cho người lao động**."*
- **`np__action_permutation` (`13` ca):**
  - *(score = `0.9430`)* **S1:** *"Hệ thống sông ngòi bao quanh phía Tây Đông và phía Nam thành phố **là** điều kiện thuận lợi..."* ↔ **S2:** *"...**tạo** điều kiện thuận lợi..."*
  - *(score = `0.9426`)* **S1:** *"Tác phẩm của Tezuka Osamu đã **thu hút** được sự chú ý..."* ↔ **S2:** *"...đã **gây** được sự chú ý..."*
  - *(score = `0.9175`)* **S1:** *"...có tác dụng thanh nhiệt, **giải độc**, tiêu thủng, lương huyết."* ↔ **S2:** *"...có tác dụng thanh nhiệt, **tăng độc**, tiêu thủng, lương huyết."*
- **`np__context_permutation` (`9` ca):**
  - *(score = `0.9443`)* **S1:** *"...bài hát mang giai điệu trữ tình, nhẹ nhàng mà Thy thích nhất **từ trước đến nay**."* ↔ **S2:** *"...mà Thy thích nhất **trước đây**."*
  - *(score = `0.9354`)* **S1:** *"\"Mississippi\" đã hoạt động liên tục **từ** Chiến tranh Thế giới thứ nhất..."* ↔ **S2:** *"Mississippi đã hoạt động liên tục **đến** Chiến tranh Thế giới thứ nhất..."*
  - *(score = `0.9255`)* **S1:** *"...**hiện** là Bí thư Đảng tổ, Chủ tịch Tập đoàn China Unicom."* ↔ **S2:** *"...**trước đây** là Bí thư Đảng tổ, Chủ tịch Tập đoàn China Unicom."*

### 5.2. Ví dụ False Negatives — Bỏ sót trùng ý (`20` ca thuộc nhóm `p`)

- *(score = `0.0510`, nhạy với dấu phẩy và lược đại từ `ông`)*
  - **S1:** *"La Văn Cầu: Nhân vật có thật, **ông** vẫn còn sống và là nhân vật trong game không xuất hiện dưới dạng nhân vật mà được kể khi màn 2 kết thúc."*
  - **S2:** *"La Văn Cầu: Nhân vật có thật, vẫn còn sống, và là nhân vật trong game, không xuất hiện dưới dạng nhân vật mà được kể khi màn 2 kết thúc."*
- *(score = `0.0511`, chỉ khác `trên khắp` ↔ `trên` và viết hoa `Ả rập` ↔ `Ả Rập`)*
  - **S1:** *"Nhạc Ả Rập cổ điển rất phổ biến **trên khắp** quần chúng..."* ↔ **S2:** *"...rất phổ biến **trên** quần chúng..."*
- *(score = `0.0527`, từ đồng nghĩa ngắn bị nghi nhầm sang đổi hành động)*
  - **S1:** *"Sau đó, anh **theo** chuyên ngành văn học tại Đại học bang New York ở Purchase."* ↔ **S2:** *"Sau đó, anh **ấy học** chuyên ngành văn học tại Đại học bang New York ở Purchase."*
- *(score = `0.0538`, đảo vị trí danh từ)*
  - **S1:** *"Có giá trị làm **cá thực phẩm** ở quy mô địa phương."* ↔ **S2:** *"**Cá** có giá trị làm **thực phẩm** ở quy mô địa phương."*
- *(score = `0.0532`, lỗi đánh máy trong dữ liệu gốc)*
  - **S1:** *"...người Colombia **gốc Áo**."* ↔ **S2:** *"...người Colombia **gốc Ácô**."*

---

## 6. Hạn chế còn tồn tại của Lần 1 (`lan1_v2`)

So với bản `v1` ([viepaws_cross_encoder_report.md](file:///e:/NLP-4/reports/lan1/viepaws_cross_encoder_report.md)), bản `lan1_v2` đã khắc phục được tình trạng ngưỡng quá thấp (`0.2411 → 0.4269`), giảm nhiệt độ hiệu chỉnh (`2.0984 → 1.2691`) và cải thiện rõ nhóm `np__role_permutation` (`82.81% → 86.98%`). Tuy nhiên, mô hình Lần 1 vẫn còn 4 hạn chế chính:

1. **Vẫn yếu nhất ở `np__role_permutation` (`25/67` lỗi ở `thr = 0.4269`, chiếm `53,2%` tổng FP):** Câu dài đảo chủ động ↔ bị động hoặc tráo cụm danh từ giữa hai mệnh đề vẫn là nút thắt lớn nhất.
2. **Đánh đổi nhẹ ở `np__action_permutation` (`94.97% → 92.74%`, từ `9` lên `13` lỗi)** và vẫn sót một số thay đổi tinh vi về giới từ/thời gian ở `np__context_permutation` (`9` lỗi).
3. **Nhạy cảm quá mức ở một số cặp đồng nghĩa `p` (`20` FN):** Dễ đánh tụt xác suất khi câu chỉ thay đổi dấu phẩy, đại từ nhân xưng ngắn hoặc từ đồng nghĩa quen thuộc (*theo / học*), ngoài ra còn vướng một ít lỗi chính tả trong dữ liệu gốc.
4. **Hạn chế về phạm vi dữ liệu `data/lan1` & vận hành:**
   - Dữ liệu nền chỉ dùng `ViePAWS` (chủ yếu câu trần thuật kiểu Wikipedia): chưa có nhiều **câu hỏi tự nhiên** và chưa được bổ sung dữ liệu chuyên trị **bẫy phủ định đối kháng** (lý do chuẩn bị bộ `data/lan2`).
   - Chưa hỗ trợ văn bản teencode, viết tắt, mất dấu (ngoài phạm vi phiên bản chuẩn).
   - Ngưỡng tối ưu trên `dev` (`0.4269`) hơi thấp nhẹ so với ngưỡng `0.5000` trên `test` (`94.01%` vs `94.18%` F1).
   - `bidirectional_avg` cần chạy forward **2 lần** cho mỗi cặp câu khác nhau (tốn gấp đôi chi phí suy luận so với `canonical_sort`), đồng thời bị giới hạn `max_length = 256` token cho cả hai câu.

---

## 7. Đánh giá Hướng chạy Lần 2 (`data/lan2`)

- **Nếu chỉ chạy lại y nguyên cấu hình trên `data/lan1`:** **Không cải thiện thêm.** Script [train_cross_encoder_v2.py](file:///e:/NLP-4/src/train_cross_encoder_v2.py) khởi tạo mới từ `vinai/phobert-base-v2` với `seed = 42` cố định, và `Dev ROC-AUC` đã đạt đỉnh ở `Epoch 3.0` (`0.9809`) trước khi bão hòa ở `Epoch 3.5–4.0`.
- **Nếu chạy Lần 2 trên `data/lan2` (`ViePAWS` + `ViANLI_negation`):**
  - Quy mô `data/lan2`: `train = 9.492` (`5.044` nhãn `0` / `4.448` nhãn `1`, gồm `8.860` cặp `ViePAWS` + `527` `vianli_asymmetric` + `105` `vianli_both_sides`), `dev = 1.182` (`+59` `vianli_asymmetric`, `+17` `vianli_both_sides`), `test = 1.175` (`+62` `vianli_asymmetric`, `+17` `vianli_both_sides`).
  - **Kỳ vọng cải thiện:** Mô hình sẽ nhận diện **bẫy phủ định** (*không, chưa, chẳng, không thể...*) tốt hơn rõ rệt và giảm báo trùng nhầm (FP) trên các cặp câu đối kháng phủ định.
  - **Lưu ý đánh đổi & thiết kế chạy Lần 2:**
    1. Toàn bộ mẫu bổ sung từ `ViANLI_negation` đều mang nhãn `0` nên tỷ lệ nhãn `train` hơi lệch về `0` (`~53,1%` vs `46,9%`); cần theo dõi `Recall` nhóm `p` và hiệu năng trên `ViePAWS test` gốc (`1.096` cặp) để tránh hồi quy.
    2. Cần báo cáo tách riêng phần `ViePAWS` (`1.096` cặp) và phần `ViANLI_negation` (`79` cặp) trên `data/lan2/test.json`, đồng thời lưu checkpoint/report vào thư mục riêng (như `lan2_v2`) để giữ nguyên checkpoint `lan1_v2/best`.
    3. Nếu muốn kéo `ViePAWS F1` vượt mốc `94.18%` ở nhóm yếu nhất `np__role_permutation`, cần bổ sung dữ liệu/augment hoán đổi vai trò hoặc nâng backbone (ví dụ `vinai/phobert-large`) hơn là chỉ chạy lặp lại cùng cấu hình.

---

## 8. Kết luận

1. **Huấn luyện lại v2 thành công và vượt trội v1 trên mọi chỉ số chính:** `Test F1` đạt **`94.01%`** (và **`94.18%`** tại ngưỡng `0.5000`, so với `93.29%` của v1), `ROC-AUC` đạt **`0.9813`**, `NLL` giảm từ `0.2054` xuống **`0.1892`**.
2. **Chiến lược trọng số loss (`1.4` cho `np__role_permutation`) + `bidirectional_avg` + `label_smoothing = 0.05` phát huy đúng mục tiêu:** giảm mạnh lỗi ở nhóm khó nhất `np__role_permutation` (`33` → `25` lỗi) đồng thời vẫn cải thiện Recall trên nhóm đồng nghĩa `p` (`95.42%` → `96.34%`).
3. **Lưu ý ngưỡng suy luận:** Trên `test`, ngưỡng mặc định `0.5000` đạt kết quả nhỉnh hơn ngưỡng `0.4269` (`Acc = 94.07%`, `F1 = 94.18%`, giảm thêm `2` lỗi FP), dù chênh lệch không lớn (`+0,17% F1`).
