# BÁO CÁO TỔNG HỢP ĐỒ ÁN THẠC SĨ
## HỆ THỐNG KHAI THÁC DỮ LIỆU GIAO THÔNG VÀ TRÍ TUỆ NHÂN TẠO NÂNG CAO NHẬN BIẾT ÙN TẮC QUA ẢNH & VIDEO (ITS)

**Phạm vi học phần:**
- **Phần I:** Báo cáo Khai thác và Xử lý Dữ liệu (*Data Mining & Data Engineering*)
- **Phần II:** Báo cáo Trí tuệ Nhân tạo Nâng cao (*Advanced AI for Intelligent Transportation Systems*)

**Kho mã nguồn & Dữ liệu chuẩn hóa:** `d:\Master\ITS` • **CSDL:** MySQL 8.0 (`its_db`, 13 bảng chuẩn hóa) • **Tái lập số liệu:** `python scripts/generate_report_assets.py`

---

# PHẦN I: BÁO CÁO KHAI THÁC VÀ XỬ LÝ DỮ LIỆU

## Chương 1. Tổng quan bài toán & Khảo sát nguồn dữ liệu

### 1.1. Đặt vấn đề nghiệp vụ
Ùn tắc giao thông đô thị tại Việt Nam có đặc thù dòng phương tiện hỗn hợp mật độ cao (xe máy chiếm đa số, xen kẽ ô tô con, xe buýt và xe tải), điều kiện ánh sáng biến thiên mạnh giữa ban ngày và ban đêm, cùng góc lắp đặt camera không đồng nhất. Để xây dựng mô hình trí tuệ nhân tạo có độ tin cậy cao, bước nền tảng quyết định là **khai thác, làm sạch, chuẩn hóa nhãn và thiết kế kho dữ liệu chống rò rỉ (Anti-Leakage Single Source of Truth)**.

### 1.2. Hiện trạng đa nguồn dữ liệu đã thu thập & tích hợp
Hệ thống hợp nhất dữ liệu từ **4 nguồn thực tế** (gồm cả **Ảnh tĩnh** và **Video**):

| Nhóm dữ liệu | Nguồn gốc | Quy mô thực tế trong dự án | Đặc thù & Vấn đề dữ liệu cần xử lý |
| :--- | :--- | :--- | :--- |
| **Ảnh CCTV Ban ngày** (`archive_daytime`) | SoICT Hackathon 2024 (AIHub #755) | **15,396** ảnh `.jpg` + `.txt` (`1280×720`) | 4 lớp `0..3`, 236 ảnh có hậu tố augment `.rf.`. |
| **Ảnh CCTV Ban đêm** (`archive_nighttime`) | SoICT Hackathon 2024 (AIHub #755) | **33,874** ảnh `.jpg` + `.txt` (`1280×720`) | **100% ảnh đã qua Roboflow augment `.rf.`**, nhưng chỉ có **16,956** khung hình gốc hợp lệ (~2x bản sao/frame) → **nguy cơ Data Leakage nghiêm trọng**. Class ID lệch offset `+4` (`4..7`). |
| **Ảnh Camera Thực tế** (`image_ds`) | Camera giao thông thực địa | **339** ảnh (`287 .jpg`, `52 .png`, đa độ phân giải) | **Chưa có nhãn** (`0 .txt`), đa góc nhìn → dùng cho quy trình auto-prelabel + kiểm duyệt thủ công làm tập `external_test` (Gold Set). |
| **Video Giao thông** (`data/videos/`) | `EYEDOL/brb-traffic-videos_RESIZED`, Roboflow Supervision, Highway Benchmark, `UIT-ADrone` | **11 video** (`6` CCTV train 06:00–08:14, `4` CCTV/cao tốc test, `1` Drone 90° vòng xoay Làng ĐH Thủ Đức) | Đa độ phân giải (`960×540` đến `4K`), đa góc nhìn (CCTV cố định vs Drone rung lắc từ độ cao 50m). |

---

## Chương 2. Quy trình Khai thác & Biến đổi Dữ liệu (Từ Dữ liệu Thô đến Đầu vào Mô hình AI)

### 2.0. Tổng quan Luồng xử lý Dữ liệu Đầu-Cuối (Raw Data → Model-Ready Pipeline)
Để chuyển hóa dữ liệu đa nguồn còn thô, nhiễu, lệch lớp và không đồng nhất kích thước thành các tensor/vector chuẩn mà mô hình học sâu có thể đọc trực tiếp, dự án xây dựng quy trình khép kín gồm **6 giai đoạn chuẩn hóa**:

```mermaid
flowchart LR
    S0["Giai đoạn 0: Dữ liệu Thô<br/>49,609 ảnh (.jpg/.png)<br/>49,270 file .txt lệch lớp<br/>11 video .mp4 + gt.csv"] --> S1["Giai đoạn 1: Kiểm định & Làm sạch<br/>SHA-256, Laplacian Blur,<br/>Brightness, Parse & Fix Box"]
    S1 --> S2["Giai đoạn 2: Chuẩn hóa & Gán nhãn<br/>Gộp 8→4 lớp, YOLO Auto-label DS,<br/>Tính PCU + Union Grid 100×100"]
    S2 --> S3["Giai đoạn 3: Lưu trữ SSOT & Duyệt<br/>MySQL 13 bảng (its_db)<br/>+ Web Review UI (manual_verified)"]
    S3 --> S4["Giai đoạn 4: Chia tập Chống Leakage<br/>Khử trùng lặp .rf. theo base_frame_id<br/>Split 70/15/15 + Tách External Test"]
    S4 --> S5["Giai đoạn 5: Đóng gói Đầu vào Model<br/>1. Tensor ảnh (3×H×W) cho CNN<br/>2. Vector 9 chiều Z-score cho MLP<br/>3. Chuẩn YOLO + Chuỗi Video"]
```

| Giai đoạn | Đầu vào (Input) | Phép biến đổi & Luật xử lý chính | Mã nguồn thực thi | Đầu ra (Output) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Ingest & Làm sạch** | Thư mục thô `data/archive/`, `data/image/ds/`, `data/videos/` | Đọc EXIF/kích thước, tính `SHA-256`, `blur_score` (Laplacian), `brightness_mean`; lọc ảnh hỏng/mờ/trùng; parse bbox YOLO và bỏ dòng `NaN`/ngoài `[0,1]`; probe FPS/thời lượng video. | [ingest.py](file:///d:/Master/ITS/src/data/ingest.py)<br>[ingest_videos.py](file:///d:/Master/ITS/src/data/ingest_videos.py) | Bảng `images` (`49,422` valid), `videos` (`11`), `vehicle_annotations` (`366,906` box archive). |
| **2. Auto-Prelabel & Chuẩn hóa lớp** | `339` ảnh `image/ds` chưa có nhãn + box ban đêm class `4..7` | Ánh xạ `class_id = raw % 4` về 4 lớp chuẩn `{0,1,2,3}`; chạy `YOLO11` (`conf>=0.25`, map COCO `{3:0,2:1,5:2,7:3}`) sinh bbox cho `image/ds`. | [autolabel_ds.py](file:///d:/Master/ITS/src/data/autolabel_ds.py) | `370,462` bbox đồng nhất 4 lớp trong `vehicle_annotations`. |
| **3. Gán nhãn Tầng 2 & Kiểm duyệt** | Bbox 4 lớp theo từng ảnh hợp lệ | Tính `pcu_score` và diện tích hợp `bbox_area_ratio` trên lưới `100×100`; tính phân vị `p50/p75` theo camera → gán `congestion_binary` & `congestion_level`; kiểm duyệt thủ công `manual_verified`. | [labeling.py](file:///d:/Master/ITS/src/data/labeling.py)<br>[server.py](file:///d:/Master/ITS/src/review/server.py) | Bảng `congestion_labels` (`49,422` nhãn 3 mức có truy vết phiên bản `v1_pcu_area`). |
| **4. Khử trùng lặp & Anti-Leakage Split** | Tập ảnh hợp lệ + nhãn trong MySQL | Lọc `is_representative = 1` (loại `16,731` bản `.rf.` trùng khung gốc); gom nhóm theo `base_frame_id` / `camera_id`, chia phân tầng `70/15/15`, khóa phiên bản `v1_full`. | [split_export.py](file:///d:/Master/ITS/src/data/split_export.py) | Bảng `dataset_splits` + Manifest CSV (`train.csv`, `val.csv`, `test.csv`, `external_test.csv`). |
| **5. Chuyển hóa sang Dạng Model hiểu được** | Manifest CSV, bảng đặc trưng MySQL, file `.mp4` | **(a) Ảnh CNN:** EXIF→RGB→Resize→Augment→Normalize ImageNet.<br>**(b) Hybrid MLP:** Trích 9 đặc trưng → chuẩn hóa Z-score.<br>**(c) YOLO11s / Video:** Export `dataset.yaml` + lọc Polygon ROI + lấy mẫu `5 FPS` trích chuỗi động học. | [dataset.py](file:///d:/Master/ITS/src/models/dataset.py)<br>[hybrid_image.py](file:///d:/Master/ITS/src/models/hybrid_image.py)<br>[export_yolo.py](file:///d:/Master/ITS/src/data/export_yolo.py) | **Tensor PyTorch**, **Vector đặc trưng 9 chiều**, **Dataset YOLO 4 lớp**, **Chuỗi thời gian Video**. |

### 2.1. Quy tắc bất biến & Kiểm định chất lượng ảnh (Quality Filtering)
Toàn bộ dữ liệu gốc trong `data/archive/`, `data/image/ds/` và `data/videos/` được bảo vệ ở chế độ **Read-Only**. Trong giai đoạn nạp dữ liệu ([ingest.py](file:///d:/Master/ITS/src/data/ingest.py)), mỗi ảnh được kiểm định tự động:
1. **Chống nạp trùng & định danh nội dung:** Tính hàm băm `SHA-256` (`file_hash_sha256`). Phát hiện và gắn cờ **`171` ảnh trùng lặp (`duplicate`)** ở tập ban đêm.
2. **Kiểm định độ sắc nét & độ sáng:** Tính phương sai toán tử Laplacian (`blur_score`) và độ sáng trung bình (`brightness_mean`). Lọc **`16` ảnh quá mờ (`blur_score < 15.0`)** hoặc cháy sáng/quá tối (`< 10.0` hoặc `> 245.0`).
3. **Tổng kết sau làm sạch:** Trong tổng số **`49,609`** ảnh đã nạp từ **`28` camera**, có **`49,422` ảnh hợp lệ (`valid`, 99.62%)** và `187` ảnh bị loại trừ an toàn khỏi huấn luyện.

![Phân bố nguồn dữ liệu và lọc chống Data Leakage](figures/fig1_data_sources.png)

### 2.2. Chuẩn hóa hệ lớp phương tiện (`8 lớp → 4 lớp`)
Tập `archive_nighttime` mã hóa nhãn phương tiện lệch `+4` (`4..7`). Hệ thống chuẩn hóa toàn bộ bằng phép ánh xạ `canonical_class_id = raw_class_id % 4` và loại bỏ mọi bounding box sai định dạng (`NaN`, tọa độ ngoài `[0, 1]`, diện tích $\le 0$), thu được **`370,462` bounding box hợp lệ** (`366,906` từ `yolo_archive` và `3,556` từ `yolo_auto` trên `image_ds`).

### 2.3. Chiến lược Chia tập Chống Data Leakage (`Group Split`)
Nếu chia ngẫu nhiên 49,422 ảnh, các bản sao augment `.rf.` từ cùng một khung hình gốc ban đêm sẽ đồng thời nằm ở cả `train` và `test`, làm sai lệch hoàn toàn kết quả đánh giá. Dự án giải quyết triệt để qua [split_export.py](file:///d:/Master/ITS/src/data/split_export.py):
- Tách `base_frame_id` (tiền tố trước `_jpg.rf.`) và chỉ giữ **1 ảnh đại diện (`is_representative = 1`)** cho mỗi khung hình gốc (`15,396` daytime + `16,956` nighttime = **`32,352` khung hình gốc độc lập**).
- Chia tập `v1_full` theo tỷ lệ **70% / 15% / 15%** phân tầng theo `congestion_binary` & `lighting_condition`:
  - **`train`: `22,647` ảnh** | **`val`: `4,854` ảnh** | **`test`: `4,851` ảnh**.
- Kiểm chứng bằng truy vấn SQL & unit test: **0 `base_frame_id` trùng lặp** xuyên split, **0 `SHA-256` trùng lặp** xuyên split, và tách riêng `image_ds` làm `external_test` (chỉ kích hoạt khi `label_source = 'manual_verified'`).

---

## Chương 3. Chiến lược Gán nhãn 2 Tầng & Kiến trúc CSDL MySQL

### 3.1. Gán nhãn Tầng 1 (Object-level) & Tầng 2 (Congestion Density Proxy)
Vì dữ liệu ảnh đơn lẻ không chứa thông tin vận tốc, hệ thống áp dụng phương pháp **Gán nhãn 2 tầng** ([labeling.py](file:///d:/Master/ITS/src/data/labeling.py)):
- **Tầng 1 (Bounding Boxes):** Chuẩn hóa 4 lớp phương tiện kèm trọng số quy đổi xe con theo tiêu chuẩn giao thông Việt Nam (**PCU — Passenger Car Unit**): `motorbike = 0.25`, `car = 1.0`, `bus = 2.0`, `truck = 2.5`:
  $$\text{PCU\_score} = 0.25 N_{\text{moto}} + 1.0 N_{\text{car}} + 2.0 N_{\text{bus}} + 2.5 N_{\text{truck}}$$
- **Tỷ lệ chiếm dụng diện tích hợp (`bbox_area_ratio`):** Tính diện tích hợp (union mask) của tất cả bounding box trên lưới rời rạc `100×100` nhằm tránh cộng trùng diện tích khi nhiều xe chồng lấp theo góc nhìn camera (đảm bảo $0 \le \text{area} \le 1.0$).
- **Tầng 2 (Nhãn ùn tắc chuẩn hóa theo từng camera — `rule_version = v1_pcu_area`):** Với mỗi nhóm camera ($\ge 100$ ảnh gốc, ngược lại fallback theo điều kiện sáng), tính phân vị `p50` và `p75`:
  - **Mức 2 (`Congested`, `congestion_binary = 1`):** $(\text{PCU} \ge p_{75}^{\text{pcu}} \land \text{PCU} \ge 6.0) \lor (\text{Area} \ge p_{75}^{\text{area}} \land \text{Area} \ge 0.18)$.
  - **Mức 1 (`Moderate`, `congestion_binary = 0`):** Không thuộc mức 2 và $(\text{PCU} \ge p_{50}^{\text{pcu}} \lor \text{Area} \ge p_{50}^{\text{area}})$.
  - **Mức 0 (`Free Flow`, `congestion_binary = 0`):** Các trường hợp còn lại.
- **Cơ chế Human-in-the-loop:** Cung cấp Web UI kiểm duyệt ([server.py](file:///d:/Master/ITS/src/review/server.py), port `8765`) cho phép người nghiên cứu sửa trực tiếp bounding box và chốt nhãn `manual_verified` (luôn được ưu tiên bảo vệ, không bị ghi đè khi chạy lại quy tắc tự động).

### 3.2. Thiết kế Kiến trúc Lưu trữ Lai & 13 Bảng MySQL (`its_db`)
File ảnh/video giữ nguyên trên hệ thống tệp cục bộ (không lưu BLOB), còn **MySQL đóng vai trò Single Source of Truth (SSOT)** với **13 bảng chuẩn hóa** ([schema.sql](file:///d:/Master/ITS/sql/schema.sql), [schema_v2.sql](file:///d:/Master/ITS/sql/schema_v2.sql), [schema_v3.sql](file:///d:/Master/ITS/sql/schema_v3.sql)) đồng bộ cho cả Ảnh tĩnh lẫn Video:

```mermaid
erDiagram
    cameras ||--o{ images : captures
    cameras ||--o{ videos : records
    cameras ||--o{ camera_rois : configures
    cameras ||--o{ inference_jobs : monitors
    images ||--o{ vehicle_annotations : contains
    vehicle_classes ||--o{ vehicle_annotations : classifies
    images ||--o{ congestion_labels : labeled_as
    images ||--o{ dataset_splits : assigned_to
    videos ||--o{ video_gt_segments : ground_truth
    inference_jobs ||--o{ video_congestion_events : detects
    inference_jobs ||--o{ video_timeline_metrics : logs_per_sec
```

### 3.3. Sản phẩm Dữ liệu Đầu ra mà Mô hình AI Trực tiếp Hiểu được (Model-Ready Representations)
Sau khi đi qua CSDL `its_db` và bước chia tập chống rò rỉ, dữ liệu được chuyển hóa thành **3 dạng cấu trúc toán học chuẩn** tương ứng với 3 họ mô hình trong Phần II:

1. **Đầu vào cho Mô hình CNN (`MobileNetV3-Small` / `ResNet18` / `ConvNeXt-Tiny`) — [dataset.py](file:///d:/Master/ITS/src/models/dataset.py):**
   - Đọc đường dẫn ảnh và nhãn từ Manifest CSV (`data/processed/manifests/v1_full/{train,val,test}.csv`).
   - Tiền xử lý từng ảnh: xoay đúng chiều theo EXIF (`ImageOps.exif_transpose`) → chuyển không gian màu `RGB` → `Resize(H, W)` (`224×224` hoặc `384×384`) → *(chỉ trên tập train)* tăng cường dữ liệu an toàn cho camera giao thông (`RandomHorizontalFlip(p=0.5)` và `ColorJitter(0.15, 0.15, 0.15)`, **tuyệt đối không lật dọc**) → chuyển thành Tensor `float32` trong `[0, 1]` và chuẩn hóa theo thống kê ImageNet ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
   - **Kích thước batch nạp vào mạng:** Tensor đầu vào $X \in \mathbb{R}^{B \times 3 \times H \times W}$ và nhãn nhị phân $y \in \{0, 1\}^{B}$.

2. **Đầu vào cho Mô hình Lai (`Hybrid Tabular MLP` — 3 mức độ) — [hybrid_image.py](file:///d:/Master/ITS/src/models/hybrid_image.py):**
   - Từ danh sách bounding box hợp lệ của ảnh (hoặc kết quả nhận diện của `YOLO11`), hệ thống rút trích **vector đặc trưng 9 chiều** giàu ngữ nghĩa giao thông:
     $$\mathbf{x} = \big[N_{\text{moto}},\; N_{\text{car}},\; N_{\text{bus}},\; N_{\text{truck}},\; N_{\text{total}},\; \text{PCU},\; \text{AreaRatio},\; \mathbb{I}_{\text{night}},\; \frac{\text{PCU}}{\max(N_{\text{total}}, 1)}\big] \in \mathbb{R}^9$$
   - Chuẩn hóa Z-score bằng trung bình $\boldsymbol{\mu}_{\text{train}}$ và độ lệch chuẩn $\boldsymbol{\sigma}_{\text{train}}$ **chỉ tính trên tập `train`** (lưu kèm trong checkpoint `.pt` để tránh rò rỉ thống kê từ `val/test`):
     $$\tilde{\mathbf{x}} = \frac{\mathbf{x} - \boldsymbol{\mu}_{\text{train}}}{\boldsymbol{\sigma}_{\text{train}}}$$
   - **Đầu ra mục tiêu:** Nhãn 3 mức $y \in \{0, 1, 2\}$ kèm vector trọng số lớp ngược tần suất cho `CrossEntropyLoss`.

3. **Đầu vào cho Huấn luyện Detector (`YOLO11s`) & Pipeline Video (`ByteTrack` / `BoT-SORT`):**
   - **Cho Fine-tune `YOLO11s` ([export_yolo.py](file:///d:/Master/ITS/src/data/export_yolo.py), [import_coco_drone.py](file:///d:/Master/ITS/src/data/import_coco_drone.py)):** Xuất tự động thành cấu trúc `images/{train,val,test}` + `labels/{train,val,test}` (mỗi dòng `class_id x_center y_center width height` chuẩn hóa `[0, 1]` với 4 lớp thống nhất) và tệp mô tả `dataset.yaml`.
   - **Cho Video Pipeline ([pipeline.py](file:///d:/Master/ITS/src/video/pipeline.py)):** Video `.mp4`/RTSP được lấy mẫu đều theo `frame_stride = round(src_fps / target_fps)` (mặc định `5 FPS`), nhận diện ở độ phân giải `640px` (`cctv`) hoặc `960px` (`drone`), lọc theo đa giác **Polygon ROI**, sau đó biến đổi thành chuỗi vector thời gian theo từng giây:
     $$\mathbf{s}_t = \big[\text{PCU}_t,\; \text{ROIOcc}_t,\; v_{\text{norm}, t},\; \text{StoppedRatio}_t,\; \text{FlowRate}_t\big]$$

#### Ví dụ minh họa luồng biến đổi 1 mẫu ảnh thực tế (`data/image/ds/000032.png`)
| Bước | Trạng thái dữ liệu | Giá trị thực tế |
| :--- | :--- | :--- |
| **1. Raw** | File ảnh chưa nhãn trên đĩa | `data/image/ds/000032.png` (ảnh camera ban đêm, `0` file `.txt`). |
| **2. Ingest** | Metadata trong bảng `images` | `quality_status='valid'`, `lighting_condition='nighttime'`, `sha256` duy nhất. |
| **3. Detect + ROI** | Bbox 4 lớp trong vùng lòng đường | `16` xe toàn ảnh → lọc ROI còn `12` xe (`0` xe máy, `8` ô tô, `1` buýt, `3` tải). |
| **4. Feature** | Vector 9 chiều trước & sau Z-score | `[0, 8, 1, 3, 12, 17.5, 0.1428, 1.0, 1.458]` → chuẩn hóa Z-score $\tilde{\mathbf{x}} \in \mathbb{R}^9$. |
| **5. Model Input/Output** | Suy luận bằng `Hybrid MLP` | Softmax `[0.000, 0.041, 0.959]` → **`CONGESTED (Mức 2)`**, lưu `job_id=1` vào MySQL. |

---

## Chương 4. Kết quả Phân tích Khám phá Dữ liệu (EDA)

Từ truy vấn trực tiếp MySQL (`docs/report/report_stats.json`), các đặc trưng thống kê cốt lõi của bộ dữ liệu như sau:

1. **Phân bố phương tiện theo ánh sáng (`370,462` đối tượng):**
   - **Ban ngày (`archive_daytime`):** Xe máy `131,048` (71.7%), Ô tô con `30,111` (16.5%), Xe tải `16,161` (8.8%), Xe buýt `5,380` (2.9%).
   - **Ban đêm (`archive_nighttime`):** Xe máy `104,435` (56.7%), Ô tô con `65,692` (35.7%), Xe tải `8,273` (4.5%), Xe buýt `5,806` (3.2%).
   - **Nhận xét khoa học:** Tỷ trọng xe máy giảm đáng kể vào ban đêm trong khi ô tô con tăng mạnh về tỷ lệ xuất hiện — phản ánh cả đặc thù giao thông đô thị lẫn độ khó khi nhận diện xe máy nhỏ trong điều kiện thiếu sáng.

![Phân bố 4 lớp phương tiện ban ngày và ban đêm](figures/fig2_vehicle_classes.png)

2. **Phân bố nhãn ùn tắc Tầng 2 (`49,422` ảnh hợp lệ):**
   - **Mức 0 (Thông thoáng):** `17,106` ảnh (`34.6%`) — trung bình `PCU = 2.95`, `Area = 3.46%`, `5.57` xe/ảnh.
   - **Mức 1 (Đông đúc):** `24,082` ảnh (`48.7%`) — trung bình `PCU = 3.88`, `Area = 5.64%`, `6.39` xe/ảnh.
   - **Mức 2 (Kẹt xe / Đông đặc):** `8,234` ảnh (`16.7%`) — trung bình `PCU = 11.92`, `Area = 19.04%`, `14.70` xe/ảnh.
   - **Phân vị toàn bộ tập:** `PCU` ($p_{50}=3.0$, $p_{75}=7.0$, $p_{90}=12.25$, $\max=48.25$); `Area` ($p_{50}=4.12\%$, $p_{75}=10.33\%$, $p_{90}=17.99\%$, $\max=63.26\%$); số xe/ảnh ($\max=64$).

![Phân bố nhãn 3 mức độ và điểm PCU](figures/fig3_congestion_distribution.png)

---

# PHẦN II: BÁO CÁO TRÍ TUỆ NHÂN TẠO NÂNG CAO

## Chương 5. Kiến trúc Hệ thống AI Lai (Hybrid Dual-Mode Engine)

Phân tích thực nghiệm ban đầu cho thấy cách tiếp cận **CNN phân loại ảnh trực tiếp (End-to-End Image Classification)** gặp hai điểm nghẽn lớn: (1) khi thu nhỏ ảnh `1280×720` về `224×224`, xe máy và phương tiện ở xa mất sạch chi tiết không gian; (2) ảnh tĩnh không có yếu tố thời gian nên không phân biệt được *đường đông chạy nhanh* với *kẹt xe thực sự*.

Do đó, hệ thống được nâng cấp lên **Kiến trúc AI Lai hai nhánh (Dual-Mode Hybrid Architecture)** kết hợp các mô hình mã nguồn mở đã được kiểm chứng:

```mermaid
flowchart TD
    IN["Đầu vào: Ảnh tĩnh hoặc Video / RTSP"] --> MODE{"Chế độ xử lý"}
    MODE -->|"Ảnh tĩnh"| DET_I["Vehicle Detector (YOLO11)<br/>+ Polygon ROI Filter"]
    DET_I --> FEAT_I["Trích xuất 9 đặc trưng giao thông<br/>4 lớp xe, Tổng xe, PCU, Occupancy, Ánh sáng"]
    FEAT_I --> MLP["Hybrid Tabular MLP (3 lớp)<br/>+ Tùy chọn CNN 384x384"]
    MLP --> OUT_I["Trạng thái 3 mức + Xác suất<br/>+ Ảnh Overlay HUD + Lưu MySQL"]

    MODE -->|"Video / Stream"| DET_V["YOLO11 + Multi-Object Tracking<br/>ByteTrack (CCTV) / BoT-SORT CMC (Drone)"]
    DET_V --> MOT["Động học giao thông<br/>Scale-Invariant Speed, Stopped Ratio,<br/>Dwell Time, VirtualLineCounter (xe/phút)"]
    MOT --> HYS["Sliding Window (15s) + Hysteresis<br/>Lọc nhiễu dừng đèn đỏ ngắn hạn"]
    HYS --> OUT_V["Video Overlay + Biểu đồ Timeline<br/>+ Sự kiện kẹt xe (MySQL)"]
```

---

## Chương 6. Mô hình Nhận diện Kẹt xe qua Ảnh: Đối chứng Baseline CNN vs Hybrid Engine

### 6.1. Nhánh Baseline CNN (`MobileNetV3-Small`, `ResNet18`, `ConvNeXt-Tiny`)
- Huấn luyện Transfer Learning trên PyTorch ([cnn.py](file:///d:/Master/ITS/src/models/cnn.py), [train.py](file:///d:/Master/ITS/src/models/train.py)) với hàm mất mát `BCEWithLogitsLoss(pos_weight)` tự động cân bằng lớp mất cân đối (`16.7%` positive), cố định `seed = 42` để đảm bảo tái lập khoa học.
- Hỗ trợ nâng độ phân giải đầu vào lên `384×384` cùng backbone `convnext_tiny` để giảm hiện tượng mất chi tiết xe nhỏ.

### 6.2. Nhánh Mô hình Lai (`YOLO11 + ROI + TabularCongestionMLP`)
Thay vì ép mạng nơ-ron tự học đếm xe từ ảnh thu nhỏ, nhánh Lai ([hybrid_image.py](file:///d:/Master/ITS/src/models/hybrid_image.py)) tách biệt rõ 2 tầng:
1. **Tầng Thị giác (Object Detection & ROI):** Chạy `YOLO11` ở độ phân giải cao (`640px` cho CCTV, `960px` cho Drone), lọc xe theo **Polygon ROI lòng đường** (`cv2.pointPolygonTest`) và tính tỷ lệ chiếm dụng lòng đường (`roi_occupancy_ratio`).
2. **Tầng Phân loại (Tabular MLP 3 lớp):** Kiến trúc `Linear(9→64) → ReLU → Dropout(0.15) → Linear(64→32) → ReLU → Linear(32→3)` huấn luyện với `CrossEntropyLoss` có trọng số lớp ngược tần suất trên toàn bộ `22,647` mẫu đặc trưng (`train`), kiểm định trên `4,854` mẫu (`val`), và đánh giá trên `4,851` mẫu (`test`).

---

## Chương 7. Mô hình Nhận diện Kẹt xe qua Video & Lọc nhiễu Đèn đỏ

Để giải quyết bản chất vật lý của ùn tắc giao thông (mật độ cao **kèm** vận tốc thấp kéo dài), pipeline Video ([src/video/](file:///d:/Master/ITS/src/video/pipeline.py)) triển khai 4 thành phần cốt lõi:
1. **Multi-Object Tracking thích ứng góc camera:**
   - Preset `cctv`: Dùng **ByteTrack** (`bytetrack.yaml`) tối ưu tốc độ trên CPU local.
   - Preset `drone`: Dùng **BoT-SORT** (`botsort.yaml`) tích hợp bù chuyển động camera (CMC) cho video Drone rung lắc như `UIT-ADrone`.
2. **Vận tốc chuẩn hóa bất biến tỷ lệ (Scale-Invariant Speed — [metrics.py](file:///d:/Master/ITS/src/video/metrics.py)):**
   Với mỗi phương tiện mang mã định danh `track_id`, vận tốc tương đối được chuẩn hóa theo chiều cao bounding box trung bình $\bar{h}$ để không phụ thuộc khoảng cách gần/xa camera:
   $$v_{\text{norm}}(t) = \frac{\sqrt{(x_t - x_{t_0})^2 + (y_t - y_{t_0})^2}}{(t - t_0) \cdot \max(\bar{h}, 0.02)} \quad (\text{bbox-heights / giây})$$
   Từ đó tính `stopped_ratio` (tỷ lệ xe có $v_{\text{norm}} < v_{\text{stop}}$) và `avg_dwell_time` (thời gian trung bình xe lưu lại trong ROI).
3. **Vạch đếm lưu lượng ảo (`VirtualLineCounter` — [line_counter.py](file:///d:/Master/ITS/src/video/line_counter.py)):** Đếm số lượng phương tiện duy nhất (không đếm trùng `track_id`) cắt qua vạch ngang $y = 0.65$ để ước lượng lưu lượng thông qua (`flow_rate_per_min` và `pcu_flow_per_min`).
4. **Cửa sổ trượt & Cơ chế Hysteresis chống báo nhầm đèn đỏ ([temporal.py](file:///d:/Master/ITS/src/video/temporal.py)):**
   - Làm mượt các chỉ số trên cửa sổ trượt `W = 15s`.
   - Trạng thái chỉ được nâng lên **`CONGESTED (Mức 2)`** khi đồng thời thỏa điều kiện mật độ cao **và** vận tốc thấp/xe dừng kéo dài liên tục ít nhất $T_{\text{confirm}}$ giây (mặc định `25s` cho CCTV đô thị) — giúp lọc bỏ các pha dừng chờ đèn đỏ ngắn hạn hoặc dao động nhiễu từng khung hình.

---

## Chương 8. Kết quả Thực nghiệm, Phân tích Sai số & Triển khai Hệ thống

### 8.1. Bảng so sánh thực nghiệm trên tập Test Ảnh (`v1_full`, `4,851` ảnh)

| Chỉ số đánh giá | Baseline CNN (`MobileNetV3-Small 224`) | Hybrid Engine (`Detector Features + MLP`) | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Accuracy (Nhị phân)** | `59.78%` | **`94.62%`** | **+34.84%** |
| **Recall / Sensitivity** | `42.87%` | **`87.23%`** | **+44.36%** |
| **Specificity** | `63.51%` | **`96.25%`** | **+32.74%** |
| **Precision** | `20.59%` | **`83.70%`** | **+63.11%** |
| **F1-Score (Nhị phân)** | `27.82%` | **`85.43%`** | **+57.61%** |
| **ROC-AUC** | `0.5511` | **`0.9854`** | **+0.4343** |
| **3-Class Accuracy / Macro-F1** | *Không hỗ trợ* | **`78.11%` / `0.7934`** | *Mở rộng 3 mức* |
| **Confusion Matrix (TN / FP / FN / TP)** | `2524 / 1450 / 501 / 376` | **`3825 / 149 / 112 / 765`** | Giảm 89.7% FP |

![So sánh hiệu năng Baseline CNN và Hybrid Engine](figures/fig4_model_comparison.png)

### 8.2. Kết quả kiểm thử Thực tế trên Ảnh & Video (End-to-End)
1. **Ảnh thực tế ban đêm (`data/image/ds/000032.png`):** Hệ thống nhận diện `12` phương tiện trong ROI (`8` ô tô, `1` xe buýt, `3` xe tải; `PCU = 17.5`, `ROI Occ = 14.28%`), phân loại chính xác **`CONGESTED`** (xác suất `95.92%`).
2. **Video cao tốc đông xe chạy nhanh (`data/videos/test/highway_mini.mp4`, `--preset cctv`):**
   - Dù mật độ đạt `max_pcu = 15.0` (`avg_pcu = 8.91`), hệ thống đo được vận tốc cao **`avg_speed_norm = 0.978 h/s`**, **`stopped_ratio = 0.0%`**, lưu lượng **`26.7 xe/phút`** → kết luận chính xác **`MODERATE`** (`has_congestion = false`), chứng minh hiệu quả vượt trội của đặc trưng động học so với chỉ đếm mật độ ảnh tĩnh.
3. **Phân tích Domain Shift & Thực nghiệm Fine-tune 4 lớp Giao thông Việt Nam (`yolo11n_vn_local`):**
   - **Tối ưu tốc độ CPU (ONNX Runtime 1.31.0):** Xuất `yolo11n.pt` sang `yolo11n.onnx` giúp giảm thời gian suy luận từ `338.3 ms/ảnh` (`2.96 FPS`, `p95 = 995 ms`) xuống còn **`206.2 ms/ảnh`** (**`4.85 FPS`**, `p95 = 308.8 ms` — tăng tốc **1.64×**).
   - **So sánh Detector COCO gốc vs Fine-tune 4 lớp Việt Nam (`yolo11n_vn_local`, 3 epochs CPU trên `250` ảnh):**
     - Bản COCO gốc (`yolo11n.onnx`) bỏ sót gần như hoàn toàn xe máy Việt Nam (`0` xe máy trên ảnh thực tế `img80.jpg` và `000396.png`, `0` xe trên video Drone `UIT-ADrone`).
     - Sau khi fine-tune nhanh `3 epochs` trên dữ liệu Việt Nam (`outputs/weights/yolo11n_vn_local.pt`): **Recall lớp `motorbike` tăng từ `0%` lên `67.9%`**, `car` Precision đạt `88.0%`, `truck` Recall đạt `85.6%`, `mAP@50 = 0.526` (`47.4 ms/ảnh` ở `416px`); phát hiện được `10–12` xe máy trên `000396.png` / `img80.jpg` và `avg_pcu = 10.38` trên `UIT-ADrone`.
   - **Đánh giá định lượng Video (`evaluate-video` trên `5` video thực tế / `318` khung hình mẫu):** `Frame Accuracy = 44.34%`, `Event TP = 1, FN = 0, FP = 4` — phân tích sai số cho thấy bản train nhanh 3 epochs còn độ chính xác lớp `truck` thấp (`Precision = 0.356`) dẫn đến một số vật thể tĩnh nền bị nhận nhầm thành xe dừng (`stopped_ratio` cao). Do đó dự án đã đóng gói sẵn bộ dữ liệu gộp **`yolo_combined` (`5,334` ảnh train + `3,390` val gồm CCTV ngày/đêm & `UIT-ADrone`)** kèm Notebook 1-click [ITS_Colab_Train_YOLO11s.ipynb](file:///d:/Master/ITS/scripts/ITS_Colab_Train_YOLO11s.ipynb) để huấn luyện đầy đủ `40 epochs` trên Google Colab GPU.

### 8.3. Kiến trúc Triển khai & Kiểm thử Tự động
- **Web App Suy luận Trực quan (`python -m src.cli app-ui --port 8780`):** Đầy đủ 3 tab (Ảnh, Video, Lịch sử MySQL), hỗ trợ **vẽ đa giác ROI bằng chuột trực tiếp trên Canvas**, chọn Preset CCTV/Drone, hỗ trợ HTTP `Range (206)` để tua video theo từng sự kiện kẹt xe.
- **Độ tin cậy phần mềm:** **`41/41` bài kiểm thử tự động (`unittest`) đạt 100%**, bao phủ từ công thức metrics, chống Data Leakage, validation ROI tự cắt, bảo mật đường dẫn API cho đến kiểm thử đánh giá Video và Hybrid.

---

## Chương 9. Kết luận & Hướng Phát triển

### 9.1. Kết luận
Dự án đã hoàn thành đồng bộ cả hai mục tiêu học phần Thạc sĩ:
1. Xây dựng thành công **quy trình khai thác, làm sạch, chống Data Leakage và CSDL MySQL 10 bảng** chuẩn hóa cho gần 50,000 ảnh và bộ video đa nguồn.
2. Nâng cấp vượt bậc hiệu năng AI nhận biết ùn tắc từ baseline CNN (`F1 = 27.8%`, `ROC-AUC = 0.551`) lên **Kiến trúc AI Lai Ảnh & Video** (`F1 = 85.4%`, `ROC-AUC = 0.985` trên tập ảnh và khả năng phân biệt đông chạy nhanh vs kẹt xe trên video), đóng gói thành ứng dụng Web chạy thực tế.

### 9.2. Hướng nghiên cứu mở rộng
- **Fine-tune `YOLO11s` đa góc nhìn (CCTV ngày/đêm + Drone `UIT-ADrone`)** trên GPU và xuất **ONNX / OpenVINO INT8** để tăng tốc độ suy luận thời gian thực trên CPU biên (Edge AI).
- **Hoàn thiện Gold Set `v2_gold` (`339/339` ảnh `image/ds` `manual_verified`)** và kết hợp **Ensemble `Hybrid MLP` + `ConvNeXt-Tiny (384×384)`**.
- **Dự báo ùn tắc tương lai (Spatio-Temporal Forecasting):** Kết hợp chuỗi thời gian lưu lượng từ nhiều camera (`camera_id`) với các mô hình chuỗi thời gian / đồ thị (ST-GNN, Transformer, AgentMove / LLM-Mob) cho học phần nghiên cứu nâng cao.
