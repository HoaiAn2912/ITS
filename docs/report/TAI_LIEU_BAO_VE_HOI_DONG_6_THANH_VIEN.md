# CẨM NANG BẢO VỆ ĐỒ ÁN TRƯỚC HỘI ĐỒNG (DÀNH CHO NHÓM 6 THÀNH VIÊN)
## Đề tài: Hệ thống Khai thác Dữ liệu và Trí tuệ Nhân tạo Nâng cao Nhận biết Ùn tắc Giao thông qua Ảnh & Video (ITS)

> **Mục đích tài liệu:** Giúp cả **6 thành viên** nắm chắc bản chất kỹ thuật, thống nhất 100% số liệu, chia vai thuyết trình mạch lạc trong **15–20 phút**, demo trực tiếp mượt mà và tự tin trả lời mọi câu hỏi phản biện khó từ hội đồng Thạc sĩ.

---

## 1. Tóm tắt dự án trong 60 giây (Elevator Pitch cho Leader mở bài)

> *"Kính thưa Hội đồng, bài toán nhận biết ùn tắc giao thông tại Việt Nam có 3 thách thức lớn: dòng xe hỗn hợp rất nhiều xe máy, điều kiện ngày/đêm thay đổi mạnh và góc camera không đồng nhất. Nếu chỉ dùng một mạng CNN phân loại ảnh thông thường sẽ mất chi tiết xe nhỏ và không phân biệt được đường đông chạy nhanh với kẹt xe thật.*
>
> *Nhóm chúng em đã xây dựng một hệ thống ITS khép kín gồm 3 trụ cột:*
> 1. ***Nền tảng dữ liệu chuẩn hóa chống rò rỉ (Anti-Leakage SSOT):*** *Làm sạch `49,609` ảnh + `11` video, chuẩn hóa 4 lớp xe Việt Nam, gán nhãn 2 tầng bằng chỉ số PCU + diện tích hợp Union Grid `100×100`, lưu trữ trên **13 bảng MySQL (`its_db`)**.*
> 2. ***Kiến trúc AI Lai cho cả Ảnh và Video:*** *Fine-tune **`YOLO11s`** 4 lớp giao thông Việt Nam trên dữ liệu gộp CCTV + Drone (`5,334` ảnh train), xuất **ONNX CPU** tăng tốc `1.64×`, kết hợp **`Hybrid MLP`** cho Ảnh (nâng `F1` từ `27.8%` lên **`85.4%`**, `ROC-AUC` từ `0.551` lên **`0.985`**) và **`ByteTrack / BoT-SORT` + Vận tốc bất biến tỷ lệ + `Hysteresis`** cho Video để phân biệt đông chạy nhanh, dừng đèn đỏ với kẹt xe thật.*
> 3. ***Ứng dụng Web hoàn chỉnh 5 Tab (`http://127.0.0.1:8780`):*** *Cho phép tải ảnh/video thực tế, vẽ vùng lòng đường ROI bằng chuột, xem báo cáo trực tiếp từ MySQL và huấn luyện lại mô hình có thanh `%` tiến độ, đạt **`46/46` kiểm thử tự động PASS**."*

---

## 2. Bảng "Số liệu Vàng" cả 6 thành viên PHẢI nói thống nhất 100%

| Hạng mục | Con số chính xác đã kiểm chứng | Ghi chú để giải thích |
| :--- | :--- | :--- |
| **Tổng ảnh đã nạp vào MySQL** | **`49,609` ảnh** (`28` camera ảnh) | `15,396` daytime + `33,874` nighttime + `339` `image/ds`. |
| **Ảnh hợp lệ sau làm sạch** | **`49,422` ảnh (`99.62%`)** | Đã lọc `16` ảnh mờ (`Laplacian < 15`) và `171` ảnh trùng `SHA-256`. |
| **Tổng bounding box chuẩn hóa** | **`370,462` box** (4 lớp) | `366,906` từ `archive` (đã gộp 8→4 lớp) + `3,556` từ `image/ds` + thêm `39,331` box từ `2,724` ảnh `UIT-ADrone`. |
| **Khung hình gốc chống Data Leakage** | **`32,352` frame gốc độc lập** | Đã loại **`16,731` bản sao augment `.rf.`** ở tập đêm trước khi chia tập. |
| **Chia tập `v1_full` (70/15/15)** | **`22,647` train / `4,854` val / `4,851` test** | **0** trùng `base_frame_id`, **0** trùng `SHA-256` xuyên split; `image/ds` giữ riêng làm `external_test`. |
| **Kho Video trong MySQL** | **`11` video** (`6` train, `4` test CCTV/cao tốc, `1` Drone) | Từ `EYEDOL CCTV`, `Roboflow`, `Highway`, `UIT-ADrone`; có `5` đoạn nhãn trong `gt.csv`. |
| **Cơ sở dữ liệu MySQL (`its_db`)** | **13 bảng chuẩn hóa** | 7 bảng lõi ảnh + 3 bảng ROI/Jobs/Events + 3 bảng Video/GT/Timeline. |
| **Baseline CNN (`MobileNetV3-Small`)** | `Acc = 59.78%`, `F1 = 27.82%`, `ROC-AUC = 0.5511` | Do thu nhỏ ảnh về `224×224` làm mất chi tiết xe máy/xe nhỏ. |
| **Hybrid Engine (`Detector + MLP`)** | **`Acc = 94.62%`**, **`Recall = 87.23%`**, **`Spec = 96.25%`**, **`F1 = 85.43%`**, **`ROC-AUC = 0.9854`** | 3-class `Macro-F1 = 0.7934`; tăng `+57.6%` F1 so với CNN thuần. |
| **Tối ưu ONNX Runtime CPU** | `338.3 ms` → **`206.2 ms/ảnh`** (`4.85 FPS`) | Nhanh hơn **`1.64×`** trung bình và giảm **`3.2×`** độ trễ đuôi `p95`. |
| **Fine-tune `YOLO11s` VN (Colab GPU)** | `5,334` ảnh train (`3,000` CCTV + `2,334` Drone), `40 epochs` | Ảnh mưa `img80.jpg`: phát hiện **`18` xe máy** (COCO gốc: `0` xe máy); `000396.png` phân loại đúng **`FREE FLOW`** vs `img80.jpg` **`CONGESTED`**. |
| **Chất lượng mã nguồn** | **`46/46` unit + E2E tests PASS** | Bao phủ metrics, anti-leakage, ROI, API, bảo mật đường dẫn, Video & Train. |

---

## 3. Kịch bản Phân công Thuyết trình cho 6 Thành viên (Tổng 18 phút)

| Thứ tự | Thành viên | Thời lượng | Nội dung trình bày chính | Điểm nhấn cần nói to, rõ |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **TV1 — Leader (Bạn)** | 2.5 phút | Đặt vấn đề, mục tiêu 2 học phần (Khai thác dữ liệu + AI nâng cao), kiến trúc tổng thể 3 tầng. | Nêu rõ tại sao không dừng ở CNN ảnh đơn lẻ mà mở rộng sang **Kiến trúc Lai Ảnh & Video**. |
| **2** | **TV2 — Data Lead (Ảnh)** | 3.5 phút | Quy trình 6 bước xử lý dữ liệu ảnh thô: lọc mờ/trùng, chuẩn hóa 8→4 lớp, gán nhãn 2 tầng (PCU + Union Grid `100×100`), chống Data Leakage `.rf.`. | Nhấn mạnh phát hiện **16,731 bản augment `.rf.` trùng khung gốc** — nếu chia random sẽ bị Data Leakage nghiêm trọng. |
| **3** | **TV3 — Data & DB Lead** | 3.0 phút | Kiến trúc Lưu trữ Lai (MySQL + Filesystem), sơ đồ ERD **13 bảng `its_db`**, và kho dữ liệu Video đa nguồn (`CCTV`, `Highway`, `UIT-ADrone`). | Giải thích tại sao **không lưu ảnh BLOB vào DB** và cách đồng bộ dữ liệu Ảnh + Video vào cùng 1 SSOT. |
| **4** | **TV4 — Detector & GPU** | 3.0 phút | Bài toán Domain Shift (COCO vs giao thông Việt Nam & Drone), gộp `yolo_combined` (`5,334` train), fine-tune `YOLO11s` 40 epochs trên Colab GPU & xuất ONNX CPU (`1.64×`). | Đưa ví dụ thực tế `img80.jpg`: COCO đếm **`0` xe máy**, `yolo11s_vn_traffic.onnx` đếm được **`18` xe máy** dưới trời mưa. |
| **5** | **TV5 — AI Nâng cao** | 3.5 phút | So sánh Baseline CNN vs Hybrid MLP (`F1: 27.8% → 85.4%`); pipeline Video (`ByteTrack`/`BoT-SORT`, vận tốc bất biến tỷ lệ $v_{\text{norm}}$, `VirtualLineCounter`, `Hysteresis` lọc đèn đỏ). | Nêu ví dụ `highway_mini.mp4`: `PCU = 15.0` nhưng tốc độ cao (`0.978 h/s`, `0%` dừng) → phân loại đúng **`MODERATE`**, không báo nhầm kẹt xe. |
| **6** | **TV6 — Hệ thống & Demo** | 2.5 phút | **Demo trực tiếp Web App 5 Tab** (`http://127.0.0.1:8780`): Ảnh (vẽ ROI), Video (overlay + tua sự kiện), Lịch sử MySQL, `Report Data`, `Train lại (%)` & kết luận `46/46` test PASS. | Trình diễn mượt theo kịch bản Mục 4 bên dưới, sau đó mời TV1 kết bài & nhận câu hỏi hội đồng. |

---

## 4. Kịch bản Demo Trực tiếp An toàn 100% (3 phút — TV6 thao tác, TV1 dẫn)

**Chuẩn bị trước giờ bảo vệ 5 phút:**
- Chạy sẵn server: `python -m src.cli app-ui --port 8780 --weights outputs/weights/yolo11s_vn_traffic.onnx`
- Mở sẵn trình duyệt Chrome tại **`http://127.0.0.1:8780`** (và chuẩn bị sẵn 3 file mẫu trong thư mục dễ chọn).

**Các bước bấm trực tiếp trên bục:**
1. **Tab 1 — Phân tích Ảnh (45 giây):**
   - Upload `000396.png` *(Xa lộ Hà Nội đường thoáng)* → bấm Phân tích → chỉ kết quả **`FREE FLOW` (Xanh)**, `ROI Occ ~8.3%`.
   - Upload `img80.jpg` *(ngã tư mưa đông xe máy)* → click chuột chấm nhanh 4 góc lòng đường ROI → bấm Phân tích → chỉ kết quả **`CONGESTED` (Đỏ, 100%)**, đếm được **`18` xe máy** dưới mưa!
2. **Tab 2 — Phân tích Video (60 giây):**
   - Upload `data/videos/test/highway_mini.mp4` (`9s`), chọn `CCTV`, `FPS = 5`, `Ngưỡng = 5s` → bấm Phân tích.
   - Khi xong (~20–30s): phát video có khung xe + `#Track_ID` + quỹ đạo + vạch đếm lưu lượng + HUD, chỉ biểu đồ Timeline và bấm vào dòng sự kiện để tua video. Nhấn mạnh: *xe đông nhưng chạy nhanh (`0.978 h/s`) nên không báo nhầm kẹt xe*.
3. **Tab 3 & Tab 4 — Lịch sử MySQL & Report Data (45 giây):**
   - Bấm **Tab 3 (Lịch sử MySQL)**: chứng minh các ảnh/video vừa chạy đã lưu vào `its_db`.
   - Bấm **Tab 4 (Report Data)**: cho hội đồng thấy 4 biểu đồ phân tích dữ liệu, bảng `model_experiments` trực tiếp từ MySQL và nút tải báo cáo Word.
4. **Tab 5 — Train lại (%) (30 giây):**
   - Bấm **Tab 5**: giới thiệu chức năng huấn luyện lại trực tiếp trên Web với thanh `%` tiến độ theo từng epoch (có thể bấm chạy thử `Hybrid MLP` 5 epochs mất ~5 giây để hội đồng thấy thanh `%` chạy từ `0% → 100%` ngay tại chỗ!).

---

## 5. Bộ 15 Câu hỏi Phản biện Khó của Hội đồng & Cách Trả lời Ăn điểm

### Nhóm 1: Về Khai thác & Xử lý Dữ liệu (TV2 & TV3 chủ công)

**Câu 1: Tại sao không đếm thẳng số lượng xe (ví dụ > 15 xe là kẹt) mà phải tính PCU và Union Area?**
> **Trả lời:** Vì hai lý do thực tế: (1) Các loại phương tiện chiếm diện tích lòng đường rất khác nhau — 10 xe máy (`PCU = 2.5`) không thể tương đương 10 xe tải (`PCU = 25.0`); (2) Góc camera đặt xa/gần khác nhau nên cùng 15 xe nhưng ở ngõ nhỏ là kẹt cứng còn trên đại lộ 6 làn lại rất thoáng. Kết hợp **PCU** (chuẩn giao thông VN: `0.25 / 1.0 / 2.0 / 2.5`) với **tỷ lệ chiếm dụng diện tích hợp (`Union Area`) trong vùng ROI** giải quyết đồng thời cả hai vấn đề này.

**Câu 2: Tại sao phải dùng lưới `100×100` để tính diện tích hợp (Union) mà không cộng thẳng diện tích `w × h` của từng bounding box?**
> **Trả lời:** Ở góc camera nhìn chéo xuống, các xe xếp nối đuôi nhau bị chồng lấp bounding box rất nhiều. Nếu cộng thẳng `sum(w × h)`, tổng diện tích có thể vượt quá `100%` (VD `1.8` hoặc `2.5`), gây méo đặc trưng. Chiếu lên lưới rời rạc `100×100` và lấy phép hợp (OR) đảm bảo phần chồng lấp chỉ tính 1 lần và tỷ lệ luôn chuẩn hóa trong `[0, 1]`.

**Câu 3: Data Leakage (rò rỉ dữ liệu) trong bộ dữ liệu này nằm ở đâu và nhóm phát hiện ra bằng cách nào?**
> **Trả lời:** Khi khảo sát tên file và hash trong `data/archive/nighttime` (`33,874` ảnh), nhóm phát hiện 100% ảnh có hậu tố `.rf.<hash>` của Roboflow augment, nhưng thực tế chỉ có **`16,956` khung hình gốc** (trung bình ~2 bản sao/frame) cộng `171` ảnh trùng `SHA-256`. Nếu chia ngẫu nhiên, các bản augment của cùng 1 cảnh sẽ nằm ở cả `train` và `test`. Nhóm đã tách `base_frame_id`, chỉ giữ 1 ảnh đại diện (`is_representative = 1`), chia theo nhóm (`Group Split`) và kiểm chứng SQL đảm bảo **0** `base_frame_id` và **0** `SHA-256` trùng xuyên split.

**Câu 4: Nhãn ùn tắc tự động `v1_pcu_area` có thực sự là kẹt xe ngoài đời thực không?**
> **Trả lời (Rất quan trọng — thể hiện tư duy khoa học chuẩn Thạc sĩ):** Nhóm định nghĩa rất minh bạch: vì ảnh đơn lẻ không có thông tin vận tốc, nhãn sinh tự động `v1_pcu_area` là **nhãn proxy mật độ phương tiện (density proxy)**, không đồng nhất hoàn toàn với quan sát ùn tắc thực địa. Chính vì vậy hệ thống thiết kế thêm **2 cơ chế kiểm chứng**: (1) Quy trình kiểm duyệt thủ công **Gold Set (`manual_verified`)** trên tập ngoài `image/ds` qua `review-ui`, và (2) **Nhánh Video** đo trực tiếp vận tốc và thời gian dừng.

**Câu 5: Tại sao tập `image/ds` (`339` ảnh) lại không đưa vào tập `train`?**
> **Trả lời:** Vì `image/ds` đến từ các camera giao thông thực địa khác hoàn toàn về góc đặt và độ phân giải so với tập `archive`. Giữ tách biệt 100% làm **`external_test`** giúp đánh giá trung thực khả năng tổng quát hóa của mô hình trên camera lạ (tránh bị "học vẹt" bối cảnh của tập train).

**Câu 6: Tại sao không lưu trực tiếp file ảnh và video vào MySQL?**
> **Trả lời:** Lưu BLOB hàng chục GB ảnh/video trong MySQL sẽ làm phình DB, chậm backup và nghẽn I/O khi DataLoader đọc dữ liệu song song. Nhóm áp dụng **Kiến trúc Lưu trữ Lai (Hybrid Storage)**: ổ đĩa giữ file media ở chế độ Read-Only, còn **13 bảng MySQL (`its_db`)** làm *Single Source of Truth* lưu metadata, tọa độ bbox, nhãn, ROI, lịch sử suy luận và thực nghiệm.

---

### Nhóm 2: Về Trí tuệ Nhân tạo Nâng cao (TV4 & TV5 chủ công)

**Câu 7: Tại sao mô hình CNN thuần (`MobileNetV3-Small`) chỉ đạt `F1 = 27.8%`, còn `Hybrid Engine` đạt tới `85.4%` (`ROC-AUC = 0.985`)?**
> **Trả lời:** Có 2 nguyên nhân chính: (1) Khi thu nhỏ ảnh camera `1280×720` về `224×224` cho CNN, mỗi chiếc xe máy chỉ còn vài pixel nên mạng mất sạch thông tin đếm phương tiện; (2) Kiến trúc Lai tách bài toán thành 2 việc chuyên biệt: `YOLO11s` chạy ở độ phân giải cao `640px` để nhận diện chính xác từng phương tiện, sau đó trích xuất 9 đặc trưng giao thông giàu ngữ nghĩa đưa vào `Hybrid MLP` 3 lớp (chuẩn hóa Z-score bằng thống kê tập `train`). Kết quả vừa chính xác vượt trội vừa **giải thích được** (biết rõ có bao nhiêu xe máy, ô tô, PCU bao nhiêu).

**Câu 8: Dùng mô hình YOLO pretrained gốc (COCO) có vấn đề gì mà phải mất công fine-tune lại?**
> **Trả lời:** Mô hình COCO gốc được huấn luyện chủ yếu trên giao thông phương Tây (ô tô là chính), nên gặp **Domain Shift** rất nặng tại Việt Nam: kiểm chứng thực tế trên ảnh ngã tư mưa `img80.jpg` cho thấy `yolo11n` COCO gốc phát hiện **`0` xe máy**, và trên video Drone `UIT-ADrone` phát hiện **`0` xe**. Sau khi nhóm gộp `5,334` ảnh CCTV Việt Nam + `UIT-ADrone` và fine-tune `YOLO11s` 40 epochs trên Colab GPU, model mới phát hiện ngay **`18` xe máy** trên `img80.jpg` và phân biệt chuẩn `FREE FLOW` vs `CONGESTED`.

**Câu 9: Làm thế nào hệ thống phân biệt được "đường đông nhưng xe đang chạy nhanh" với "kẹt xe thực sự"?**
> **Trả lời:** Đây chính là lý do nhóm xây dựng nhánh **Video Tracking**. Thay vì chỉ nhìn mật độ ảnh tĩnh, hệ thống dùng **ByteTrack / BoT-SORT** bám theo từng `track_id` để đo đồng thời **vận tốc chuẩn hóa $v_{\text{norm}}$**, **tỷ lệ xe dừng (`stopped_ratio`)** và **lưu lượng qua vạch (`VirtualLineCounter`)**. Một đoạn đường chỉ được kết luận `CONGESTED` khi **mật độ cao VÀ vận tốc thấp/xe dừng kéo dài**. Thực nghiệm trên `highway_mini.mp4` (`max_pcu = 15.0` nhưng `avg_speed_norm = 0.978 h/s`, `stopped_ratio = 0%`) đã chứng minh hệ thống không báo nhầm kẹt xe.

**Câu 10: Nếu xe dừng chờ đèn đỏ thì hệ thống có báo nhầm thành kẹt xe không?**
> **Trả lời:** Nhóm giải quyết bằng bộ lọc **Sliding Window (`15s`) kết hợp máy trạng thái `Hysteresis`** trong `src/video/temporal.py`: trạng thái chỉ được nâng lên `CONGESTED (Mức 2)` khi mật độ cao + xe dừng duy trì **liên tục tối thiểu $T_{\text{confirm}}$ giây** (mặc định `25s`, có thể cấu hình theo chu kỳ đèn của từng nút giao), và chỉ hạ xuống khi thông thoáng liên tục $\ge 10s$. Nhờ vậy các pha dừng đèn đỏ ngắn hạn hoặc che khuất tạm thời không gây báo động giả.

**Câu 11: Tại sao trong Video nhóm đo vận tốc bằng đơn vị `bbox-heights / giây` thay vì `km/h`?**
> **Trả lời:** Để đo chính xác `km/h` bắt buộc phải đo đạc thực địa 4 điểm tọa độ ngoài đường để tính ma trận Homography cho từng camera riêng biệt — điều này không khả thi khi người dùng upload video từ camera bất kỳ. Chuẩn hóa quãng đường dịch chuyển theo **chiều cao bbox trung bình $\bar{h}$** của chính chiếc xe đó tạo ra đại lượng **bất biến theo khoảng cách phối cảnh** (xe gần to và xe xa nhỏ chạy cùng tốc độ thực sẽ có $v_{\text{norm}}$ tương đương nhau). *(Schema bảng `camera_rois` vẫn có sẵn cột `calibration_json` để mở rộng quy đổi `km/h` khi có thông số hiệu chuẩn).*

**Câu 12: Với video Drone (`UIT-ADrone`) bị rung lắc/trôi camera thì vận tốc xe có bị tính sai không?**
> **Trả lời:** Nhóm đã thiết kế sẵn **`--preset drone`** dùng thuật toán **`BoT-SORT`** (`botsort.yaml`) thay cho `ByteTrack`. `BoT-SORT` tích hợp sẵn **Camera Motion Compensation (CMC)** dùng trích xuất đặc trưng nền để bù chuyển động của Drone, giúp ổn định `track_id` và giảm sai số vận tốc do rung lắc.

---

### Nhóm 3: Về Kỹ thuật Hệ thống, Hiệu năng & Mở rộng (TV1 & TV6 chủ công)

**Câu 13: Máy không có GPU (chỉ có CPU Intel i3) thì hệ thống có chạy thực tế được không?**
> **Trả lời:** Hoàn toàn chạy được nhờ 3 tối ưu: (1) Tách biệt khâu train nặng (`YOLO11s` 40 epochs) lên **Google Colab GPU**; (2) Xuất mô hình sang **ONNX Runtime CPU** giúp tăng tốc **`1.64×`** (`206.2 ms/ảnh`, gần `5 FPS`, giảm `3.2×` độ trễ đuôi `p95`); (3) Trong nhánh Video dùng **Frame Sampling** lấy mẫu `5 FPS` thay vì `30 FPS`, giảm `6×` tải CPU mà không ảnh hưởng chất lượng tracking.

**Câu 14: Nhóm làm thế nào để đảm bảo tính tái lập khoa học (Reproducibility) và kiểm soát chất lượng phần mềm?**
> **Trả lời:** (1) Mọi thực nghiệm đều cố định `seed = 42`, lưu đầy đủ siêu tham số, phiên bản split, `snapshot_sha256` và metrics vào bảng `model_experiments` trong MySQL; (2) Toàn bộ dữ liệu báo cáo & 4 biểu đồ được sinh tự động bằng script `generate_report_assets.py` trực tiếp từ MySQL (không nhập tay); (3) Dự án có bộ **`46/46` kiểm thử tự động (`unittest`)** kiểm tra từ công thức toán học chia cho 0, chặn đa giác ROI tự cắt, chống path traversal API đến E2E 13 bảng MySQL.

**Câu 15: Hạn chế hiện tại và hướng phát triển tiếp theo của đề tài là gì?**
> **Trả lời (Trả lời thẳng thắn, có chiều sâu học thuật):**
> 1. *Hoàn thiện Gold Set thực địa:* Tiếp tục kiểm duyệt đủ `339/339` ảnh `image/ds` (`v2_gold`) và mở rộng bộ video có nhãn dừng đèn đỏ nhiều chu kỳ để đánh giá `Red-light False Alarm Rate` trên quy mô lớn hơn.
> 2. *Dự báo ùn tắc tương lai (Spatio-Temporal Forecasting):* Hiện hệ thống giải quyết tốt bài toán **nhận biết (detection)** ở thời điểm hiện tại; nhờ bảng `video_timeline_metrics` và `camera_id` đã chuẩn hóa trong MySQL, bước tiếp theo có thể ứng dụng **ST-GNN / Transformer / LLM-Mob** để **dự báo** trước ùn tắc 15–30 phút trên toàn mạng lưới nút giao.
> 3. *Triển khai Production đa camera:* Đóng gói Docker kèm giới hạn cứng CPU/RAM và hàng đợi job train để triển khai an toàn trên server chung có Reverse Proxy.
