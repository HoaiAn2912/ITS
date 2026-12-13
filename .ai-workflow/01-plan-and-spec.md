# ĐẶC TẢ KỸ THUẬT & KẾ HOẠCH TRIỂN KHAI (PLAN & SPEC)
**Dự án:** Phân tích dữ liệu hình ảnh phương tiện để dự đoán sự ùn tắc giao thông (ITS — Intelligent Transportation System)  
**Phạm vi:** Đồ án môn Phân tích dữ liệu (Thạc sĩ) & Chuẩn hóa nền tảng dữ liệu/mô hình tái sử dụng cho học phần nâng cao.  
**Trạng thái:** v1.2 `[ĐÃ CẬP NHẬT THEO REVIEW]` (Vòng 2: Bổ sung yêu cầu truy vết siêu tham số, seed tái lập và đánh giá chéo `external_test` trước khi Train Full)

---

## 0. PHÂN TÍCH HIỆN TRẠNG DỮ LIỆU & MÔI TRƯỜNG LOCAL

Kết quả khảo sát thực tế thư mục `d:\Master\ITS\data` và môi trường máy local:

### 0.1. Hiện trạng bộ dữ liệu (`49,609` ảnh)
| Tập dữ liệu | Đường dẫn | Số ảnh | Nhãn hiện có | Độ phân giải | Đặc điểm quan trọng & Rủi ro |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Daytime Archive** | `data/archive/daytime` | 15,396 `.jpg` | 15,396 `.txt` (YOLO) | `1280×720` | 16 camera (`cam_01`..`cam_23`), 236 ảnh có `.rf.`. Class ID: `0, 1, 2, 3`. Mật độ xe/ảnh (mẫu): p50=9, p75=14, p90=26, max=55. |
| **Nighttime Archive** | `data/archive/nighttime` | 33,874 `.jpg` | 33,874 `.txt` (YOLO) | `1280×720` | 100% ảnh đã qua Roboflow augment (`.rf.<hash>`), nhưng thực chất chỉ có **16,964 khung hình gốc** (~2 bản/frame) -> **Nguy cơ Data Leakage cực cao** nếu chia random! Class ID bị lệch offset `+4` (`4, 5, 6, 7`). Có vết viền xoay bbox do Roboflow augment. Mật độ xe/ảnh: p50=4, p75=9, p90=13, max=33. |
| **Real-world DS** | `data/image/ds` | 339 (`287 .jpg`, `52 .png`) | **Chưa có nhãn** (`0 .txt`) | Không đồng nhất (`768×432`, `800×450`, `1280×720`, `1920×1080`) | Ảnh camera thực tế (VD: `XLHN-Nga4TD`), rất giá trị làm tập **External Test / Real-world Validation** sau khi gán nhãn bán tự động + kiểm duyệt. |

### 0.2. Hiện trạng môi trường Local
- **Python:** `3.14.6` — Đã cài sẵn `torch` (`2.15.0+cpu`), `ultralytics` (`8.4.213`), `cv2` (`5.0.0`), `PIL` (`13.0.0`), `pandas` (`3.0.6`), `numpy` (`2.5.3`), `pymysql` (`2.2.8`).
- **Phần cứng:** **CPU-only** (Intel UHD Graphics 620, không có GPU NVIDIA). Do đó pipeline huấn luyện phải tối ưu cho CPU local (Transfer Learning backbone nhẹ + hỗ trợ chế độ `max_samples` / smoke-train nhanh) đồng thời tự động dùng `cuda` khi chạy trên Colab/Server có GPU.
- **Cơ sở dữ liệu:** Dịch vụ `MySQL80` đang chạy (`Running`) trên máy local.

---

## 1. MỤC TIÊU NGHIỆP VỤ & GIẢI ĐÁP HỎI ĐÁP

### 1.1. Mục tiêu nghiệp vụ
Xây dựng hệ thống khép kín (end-to-end) gồm 4 trụ cột:
1. **Chuẩn hóa & Làm sạch dữ liệu hình ảnh (Data Curation):** Đồng nhất hệ lớp phương tiện giữa ban ngày/ban đêm, lọc ảnh lỗi/mờ/trùng lặp, xử lý vấn đề ảnh augment `.rf.` để loại bỏ rò rỉ dữ liệu.
2. **Hệ thống gán nhãn 2 tầng & Kho dữ liệu chuẩn (Labeling & MySQL SSOT):** Biến đổi dữ liệu tọa độ xe (YOLO) thành nhãn ùn tắc có cơ sở khoa học giao thông (PCU + Tỉ lệ chiếm dụng diện tích), bổ sung nhãn cho tập `image/ds`, và lưu trữ chuẩn hóa trong **MySQL** để tái sử dụng lâu dài cho học phần nâng cao.
3. **Mô hình Học sâu dự đoán ùn tắc (Deep Learning CNN):** Huấn luyện mô hình CNN (Transfer Learning trên PyTorch) dự đoán trạng thái ùn tắc trực tiếp từ ảnh camera giao thông.
4. **Đánh giá khoa học & Truy vết thực nghiệm (Evaluation & Tracking):** Đánh giá đầy đủ bằng `Accuracy`, `Recall (Sensitivity)`, `Specificity` (kèm `Precision`, `F1`, `ROC-AUC`, `Confusion Matrix`), tách riêng hiệu năng ngày/đêm và lưu vết toàn bộ thực nghiệm vào MySQL.

### 1.2. Giải đáp trực tiếp 2 câu hỏi của người dùng

#### Câu hỏi 1: Đánh nhãn dữ liệu ảnh này như thế nào?
Áp dụng chiến lược **Gán nhãn 2 tầng (Two-Tier Labeling)** — vừa tận dụng tối đa 49,270 file `.txt` có sẵn, vừa đảm bảo tính khoa học cho bài toán dự đoán ùn tắc:
- **Tầng 1 — Nhãn cấp đối tượng (Vehicle Bounding Boxes):**
  - Với `archive/daytime` và `archive/nighttime`: Kế thừa file `.txt` sẵn có nhưng **bắt buộc ánh xạ gộp lớp** từ 8 ID về 4 lớp phương tiện chuẩn:
    - `0` & `4` → `0: motorbike` (Xe máy)
    - `1` & `5` → `1: car` (Ô tô con)
    - `2` & `6` → `2: bus` (Xe buýt)
    - `3` & `7` → `3: truck` (Xe tải)
    - Thông tin ngày/đêm được tách thành cột metadata `lighting_condition` (`daytime` / `nighttime`).
  - Với `image/ds` (339 ảnh chưa có nhãn): Dùng quy trình **Bán tự động (Auto-Prelabeling + Human-in-the-loop)**: chạy model YOLO (`ultralytics`) để tự động nhận diện 4 loại xe và lưu với trạng thái `source = 'yolo_auto'`, sau đó xuất danh sách ảnh độ tin cậy thấp hoặc toàn bộ 339 ảnh để người nghiên cứu kiểm duyệt/sửa nhanh và chốt `manual_verified`.
- **Tầng 2 — Nhãn cấp ảnh (Traffic Density Proxy / Congestion Label) `[ĐÃ CẬP NHẬT THEO REVIEW]`:**
  - **Làm rõ định nghĩa khoa học:** Do bộ dữ liệu chỉ là ảnh đơn lẻ (không có vận tốc, thời gian chờ hay chuỗi thời gian), nhãn sinh tự động theo quy tắc `v1_pcu_area` được định danh chính thức là **nhãn proxy mật độ phương tiện (density proxy)**, không đồng nhất với quan sát ùn tắc thực địa. Mọi đánh giá trên nhãn `rule_auto` đo khả năng CNN học lại quy tắc mật độ; chỉ tập **Gold Set (`manual_verified`)** do con người kiểm định độc lập mới dùng để đánh giá độ phù hợp với trạng thái ùn tắc thực tế.
  - Không dùng ngưỡng đếm số xe thô (vì 10 xe máy ≠ 10 xe tải và góc camera khác nhau). Thay vào đó dùng **Chỉ số Quy đổi xe con (PCU — Passenger Car Unit)** kết hợp **Tỉ lệ chiếm dụng diện tích bounding box (`bbox_area_ratio`)**:
    - Trọng số PCU tham chiếu chuẩn giao thông Việt Nam: `motorbike = 0.25`, `car = 1.0`, `bus = 2.0`, `truck = 2.5`.
    - $\text{PCU\_score} = 0.25 \cdot N_{\text{moto}} + 1.0 \cdot N_{\text{car}} + 2.0 \cdot N_{\text{bus}} + 2.5 \cdot N_{\text{truck}}$
    - Tính `bbox_area_ratio`: tỉ lệ diện tích hợp (union mask trên lưới `100×100`) của các bounding box xe so với diện tích ảnh.
    - Chuẩn hóa theo **từng camera** (trên tập ảnh đại diện hợp lệ với camera có $\ge 100$ ảnh gốc; ngược lại fallback theo ngưỡng toàn cục theo điều kiện sáng) để gán nhãn:
      - **Nhãn nhị phân (`congestion_binary`)** — dùng cho mục tiêu chính (Accuracy, Recall, Specificity): `0` (Thông thoáng / mật độ thấp), `1` (Đông đặc / proxy ùn tắc).
      - **Nhãn 3 mức (`congestion_level`)** — lưu sẵn cho học phần nâng cao: `0` (Thông thoáng), `1` (Đông đúc), `2` (Đông đặc / ùn tắc).
  - **Kiểm định Gold Set (tách biệt với kiểm duyệt bbox):** File CSV review (`export-review` / `import-review`) chỉ xác nhận **nhãn cấp ảnh** (không xác nhận chất lượng từng bbox). Người nghiên cứu chỉ điền `review_confirmed = 1` cho các dòng đã thực sự kiểm tra bằng mắt; hệ thống ghi đè nhãn chính thức với `label_source = 'manual_verified'`. Tập `image/ds` **chỉ được xuất vào `external_test`** sau khi có `label_source = 'manual_verified'`.

#### Câu hỏi 2: Lưu dữ liệu nhãn vào đâu (khi đã có MySQL)?
Áp dụng **Kiến trúc Lưu trữ Lai (Hybrid Storage: MySQL + Local Filesystem)**:
- **File ảnh (`.jpg`/`.png`) KHÔNG lưu dạng BLOB vào MySQL** (tránh phình DB hàng chục GB và gây chậm I/O). Ảnh gốc giữ nguyên **read-only** tại `data/archive` và `data/image/ds`; ảnh đã xử lý/chuẩn hóa (nếu export) lưu tại `data/processed/`.
- **MySQL (`its_db`) đóng vai trò Single Source of Truth (SSOT)** lưu trữ 7 bảng chuẩn hóa:
  1. Danh mục camera (`cameras`)
  2. Metadata & chất lượng từng ảnh (`images`)
  3. Từ điển lớp xe & trọng số PCU (`vehicle_classes`)
  4. Toàn bộ bounding box đã chuẩn hóa (`vehicle_annotations`)
  5. Nhãn ùn tắc 2 cấp + chỉ số PCU/Area theo phiên bản quy tắc (`congestion_labels`)
  6. Phiên bản chia tập Train/Val/Test chống rò rỉ dữ liệu (`dataset_splits`)
  7. Nhật ký huấn luyện & chỉ số đánh giá mô hình (`model_experiments`)
- **Cơ chế Export cho Deep Learning:** Trước khi huấn luyện, hệ thống truy vấn MySQL và xuất ra file manifest nhẹ (`data/processed/manifests/{split_version}/{train,val,test}.csv` và tùy chọn nhãn YOLO chuẩn hóa) để PyTorch `DataLoader` đọc trực tiếp với tốc độ cao nhất, đồng thời dễ mang lên Google Colab / Kaggle GPU cho học phần nâng cao.

---

## 2. LUỒNG XỬ LÝ (USER FLOW & DATA FLOW)

```mermaid
flowchart TD
    A["Raw Data<br/>archive/daytime, archive/nighttime, image/ds"] --> B["Stage 1: Init DB & Ingest Metadata<br/>Quét ảnh, tính hash, blur, brightness, tách camera & base_frame_id"]
    B --> C["Stage 2: Parse & Unify Tầng 1 Labels<br/>Chuẩn hóa YOLO class_id % 4 -> vehicle_annotations"]
    B --> D["Stage 2b: Auto-Prelabel image/ds<br/>Chạy YOLO ultralytics cho 339 ảnh -> yolo_auto"]
    C --> E["Stage 3: Quality Filtering & Deduplication<br/>Loại ảnh hỏng/mờ, đánh dấu bản .rf. trùng lặp"]
    D --> E
    E --> F["Stage 4: Tầng 2 Congestion Labeling<br/>Tính PCU_score & bbox_area_ratio -> congestion_labels"]
    F --> G["Stage 4b (Optional): Human Verification<br/>Xuất HTML/CSV review -> import manual_verified vào MySQL"]
    F --> H["Stage 5: Anti-Leakage Split & Export<br/>Group split theo base_frame_id / camera_id -> dataset_splits & CSV manifests"]
    G --> H
    H --> I["Stage 6: CNN Training (PyTorch)<br/>MobileNetV3-Small / ResNet18 Transfer Learning"]
    I --> J["Stage 7: Evaluation & Experiment Logging<br/>Accuracy, Recall, Specificity, Confusion Matrix -> model_experiments + Report"]
    J --> K["Stage 8: Inference CLI<br/>Dự đoán ảnh mới -> trả xác suất ùn tắc & lưu kết quả"]
```

### Chi tiết từng bước:
1. **Khởi tạo CSDL (`init_db`):** Đọc cấu hình từ `.env`, tạo database `its_db` (nếu chưa có), tạo 7 bảng + index + seed bảng `vehicle_classes` (4 lớp chuẩn + trọng số PCU).
2. **Nạp ảnh & Kiểm tra chất lượng (`ingest_data`):**
   - Duyệt đệ quy `data/archive/daytime`, `data/archive/nighttime`, `data/image/ds`.
   - Với mỗi ảnh: tính `sha256` (chống nạp trùng file), đọc kích thước `(width, height)`, kiểm tra ảnh hỏng (`corrupt`), tính độ sắc nét (`Laplacian variance` -> `blur_score`), độ sáng trung bình (`brightness_mean`).
   - Trích xuất `camera_code` (regex `^(cam_\d+)` hoặc `'unknown_night'` / `'ds_external'`), `base_frame_id` (tách phần trước `_jpg.rf.`), cờ `is_augmented` (`'.rf.' in filename`).
   - Với tập `archive`: đọc file `.txt` tương ứng, validate 5 cột YOLO `(class_id, xc, yc, w, h)`, chuẩn hóa `canonical_class = raw_class % 4`, nạp hàng loạt (`executemany` batch size 5,000) vào `vehicle_annotations`.
3. **Gán nhãn bán tự động cho `image/ds` (`autolabel_ds`):**
   - Dùng `ultralytics` (mặc định `yolo11n.pt` hoặc `yolov8n.pt`, ánh xạ COCO `motorcycle(3)->0, car(2)->1, bus(5)->2, truck(7)->3`, ngưỡng `conf >= 0.25`) để dự đoán phương tiện trên 339 ảnh `data/image/ds`.
   - Lưu bounding box vào `vehicle_annotations` với `source = 'yolo_auto'`.
   - Hỗ trợ lệnh xuất/nhập file CSV kiểm duyệt thủ công (`export_review` / `import_review`) để người dùng xác nhận nhãn `manual_verified`.
4. **Tính nhãn ùn tắc Tầng 2 (`compute_congestion_labels`):**
   - Tổng hợp từ `vehicle_annotations` (chỉ tính box hợp lệ `is_valid = 1`) cho từng ảnh hợp lệ (`quality_status = 'valid'`).
   - Tính `motorbike_count`, `car_count`, `bus_count`, `truck_count`, `total_vehicles`, `pcu_score`, `bbox_area_ratio` (tính union diện tích trên lưới chuẩn hóa để tránh cộng trùng các xe chồng lấp).
   - Tính ngưỡng phân vị theo `camera_id` (hoặc toàn cục theo `lighting_condition` nếu camera < 100 ảnh gốc) và gán `congestion_binary` (`0/1`) + `congestion_level` (`0/1/2`) vào bảng `congestion_labels` gắn với `rule_version` (VD: `v1_pcu_area`).
5. **Chia tập dữ liệu chống rò rỉ & Export (`create_split`):**
   - **Mặc định chỉ lấy 1 đại diện duy nhất cho mỗi `base_frame_id`** (khử trùng lặp ~2x của tập `nighttime` `.rf.`) khi tạo tập chuẩn, đảm bảo **0% ảnh cùng `base_frame_id` xuất hiện ở cả `train` và `val/test`**.
   - Hỗ trợ 2 chiến lược split cấu hình được:
     - `group_frame` (mặc định): Stratified Group Split theo `base_frame_id` (70% train / 15% val / 15% test), cân bằng tỷ lệ `congestion_binary` và `lighting_condition`.
     - `group_camera`: Chia tách hẳn `camera_id` giữa train và test (kiểm tra tổng quát hóa sang camera mới).
   - Giữ tập `image/ds` làm `external_test` riêng biệt (không trộn vào `train`).
   - Lưu kết quả vào `dataset_splits` và xuất file CSV manifest vào `data/processed/manifests/<split_version>/`.
6. **Huấn luyện CNN (`train_cnn`):**
   - Đọc manifest CSV, tiền xử lý ảnh: Resize/Letterbox về `224×224`, chuẩn hóa RGB theo ImageNet mean/std; data augmentation nhẹ trên tập train (`RandomHorizontalFlip`, `ColorJitter` nhẹ — không xoay lật dọc vì ảnh camera giao thông luôn đứng).
   - Mô hình: PyTorch Transfer Learning (`mobilenet_v3_small` mặc định cho tốc độ tối ưu trên CPU local; hỗ trợ chọn `resnet18` / `efficientnet_b0`).
   - Xử lý mất cân bằng lớp bằng `BCEWithLogitsLoss(pos_weight=...)` tính tự động từ tập `train`.
   - Hỗ trợ tham số `--max-train-samples`, `--epochs`, `--batch-size`, `--freeze-backbone` để chạy thử nghiệm nhanh trên CPU local và chạy full dataset trên GPU.
   - Lưu trọng số tốt nhất (`best_model.pt`) dựa trên `F1-score` hoặc `Balanced Accuracy = (Recall + Specificity) / 2` trên tập `val`.
7. **Đánh giá & Ghi log thực nghiệm (`evaluate_cnn`):**
   - Đánh giá trên tập `test` (và `external_test` nếu đã có nhãn).
   - Tính đầy đủ: `Accuracy`, `Recall (Sensitivity)`, `Specificity`, `Precision`, `F1-Score`, `ROC-AUC`, `Confusion Matrix (TN, FP, FN, TP)`.
   - Tách báo cáo con theo `daytime` vs `nighttime` để phân tích sai số.
   - Ghi kết quả vào bảng `model_experiments` trong MySQL và xuất báo cáo JSON/Markdown tại `outputs/reports/`.
8. **Suy luận ảnh mới (`predict`):**
   - Nhận đường dẫn 1 ảnh hoặc thư mục ảnh -> tiền xử lý chuẩn -> chạy model `best_model.pt` -> xuất nhãn dự đoán (`congested` / `non_congested`) kèm xác suất.

---

## 3. QUY TẮC NGHIỆP VỤ (BUSINESS RULES)

1. **BR-01 (Bất biến dữ liệu gốc):** Tuyệt đối KHÔNG sửa, xóa, hay ghi đè bất kỳ file nào trong `data/archive/` và `data/image/ds/`. Mọi dữ liệu dẫn xuất phải ghi vào `data/processed/` hoặc `outputs/`.
2. **BR-02 (Chuẩn hóa hệ lớp phương tiện):**
   - Mọi class ID trong `archive/daytime` (`0..3`) và `archive/nighttime` (`4..7`) bắt buộc ánh xạ về 4 lớp chuẩn: `canonical_class_id = raw_class_id % 4`.
   - Bỏ qua các dòng `.txt` sai định dạng (không đủ 5 giá trị số, `class_id` ngoài `0..7`, hoặc tọa độ `xc, yc, w, h` nằm ngoài `(0, 1]`, diện tích `w * h <= 0`). Ghi nhận số dòng lỗi vào log ingestion.
3. **BR-03 (Lọc chất lượng ảnh):**
   - Ảnh không mở được bằng PIL/OpenCV hoặc kích thước `< 64×64` -> `quality_status = 'corrupt'` (loại khỏi huấn luyện).
   - Ảnh quá mờ (`blur_score < 15.0`, cấu hình được) hoặc quá tối/cháy sáng (`brightness_mean < 10.0` hoặc `> 245.0`) -> `quality_status = 'blurry'` (gắn cờ loại trừ, không xóa file gốc).
   - Ảnh trùng `file_hash_sha256` -> bỏ qua/đánh dấu `duplicate` (idempotent khi chạy lại script ingestion).
4. **BR-04 (Chống Data Leakage cho ảnh `.rf.`):**
   - Khi tách `base_frame_id`: nếu tên file chứa `_jpg.rf.`, `base_frame_id` là phần tiền tố trước `_jpg.rf.`; ngược lại là tên file không có phần mở rộng.
   - Trong cùng một `split_version`, hai ảnh có cùng `(dataset_source, base_frame_id)` **tuyệt đối không được** nằm ở hai tập khác nhau (`train` vs `val`/`test`).
   - **BR-04b (Khóa phiên bản split & kiểm tra chéo hash) `[ĐÃ CẬP NHẬT THEO REVIEW]`:**
     - Một `split_version` đã xuất **không được ghi đè** khi dữ liệu/nhãn đổi; mọi thay đổi phải tạo `split_version` mới kèm lưu `metadata.json` (`rule_version`, `strategy`, `seed`).
     - Không để ảnh trùng `file_hash_sha256` hoặc trùng `(dataset_source, camera_id, base_frame_id)` xuất hiện ở 2 split khác nhau.
     - Ảnh `image/ds` chỉ đưa vào `external_test` khi `label_source = 'manual_verified'`.
     - Các tham số `--limit-per-source` và `--max-train-samples` chỉ phục vụ smoke test kỹ thuật, không dùng cho kết luận khoa học.
     - Khi tập đánh giá có mẫu số bằng 0 (ví dụ `TP+FN=0`, `TN+FP=0`) hoặc chỉ có 1 lớp, các chỉ số tương ứng (`recall`, `specificity`, `roc_auc`) trả về `null` (không bịa giá trị `0`).
5. **BR-05 (Công thức gán nhãn ùn tắc Tầng 2 — `rule_version = 'v1_pcu_area'`):**
   - Trọng số PCU: `motorbike = 0.25`, `car = 1.0`, `bus = 2.0`, `truck = 2.5`.
   - Tính `bbox_area_ratio` trên lưới rời rạc `100×100` (union mask) để tránh tổng diện tích vượt quá `1.0` khi nhiều xe xếp chồng góc nhìn camera.
   - Điểm mật độ chuẩn hóa theo nhóm (`camera_id` nếu số ảnh gốc hợp lệ của camera $\ge 100$, ngược lại gom theo `lighting_condition`):
     - Tính phân vị `p50_pcu`, `p75_pcu` và `p50_area`, `p75_area` trên tập ảnh đại diện hợp lệ của nhóm đó.
     - Nhãn **nhị phân (`congestion_binary`)**:
       - `1` (`congested`) nếu `(pcu_score >= p75_pcu AND pcu_score >= 6.0)` HOẶC `(bbox_area_ratio >= p75_area AND bbox_area_ratio >= 0.18)`.
       - `0` (`non_congested`) trong các trường hợp còn lại.
     - Nhãn **3 mức (`congestion_level`)**:
       - `2` (`congested`): khi `congestion_binary == 1`.
       - `1` (`moderate`): khi `congestion_binary == 0` VÀ `(pcu_score >= p50_pcu OR bbox_area_ratio >= p50_area)`.
       - `0` (`free_flow`): còn lại.
   - Nhãn có `label_source = 'manual_verified'` **luôn có độ ưu tiên cao hơn** và không bị ghi đè khi chạy lại lệnh tính `rule_auto`.
6. **BR-06 (Bảo mật & Cấu hình MySQL):**
   - Không hardcode mật khẩu MySQL trong source code. Đọc thông tin kết nối (`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`) từ file `.env` (có kèm `.env.example` và thêm `.env` vào `.gitignore`).
   - Toàn bộ câu lệnh SQL dùng parameterized queries qua `pymysql` để chống SQL Injection.
7. **BR-07 (Giới hạn thư viện & Khả năng chạy local CPU):**
   - Ưu tiên tối đa các thư viện đã cài sẵn (`torch`, `ultralytics`, `cv2`, `PIL`, `pandas`, `numpy`, `pymysql`). Chỉ bổ sung tối thiểu các gói nhẹ thực sự cần thiết: `torchvision` (cho pretrained MobileNetV3/ResNet18), `python-dotenv`, `pyyaml`, `tqdm`. Không cài `tensorflow` hay thư viện nặng dư thừa.
   - Tự tính `Accuracy`, `Recall`, `Specificity`, `Precision`, `F1`, `ROC-AUC`, `Confusion Matrix` bằng `numpy` thuần (không bắt buộc cài `scikit-learn`).
8. **BR-08 (Truy vết thực nghiệm, tái lập khoa học & đánh giá chéo `external_test`) `[ĐÃ CẬP NHẬT THEO REVIEW]`:**
   - **BR-08a (Lưu đầy đủ siêu tham số & `run_name`):** `train` phải lưu vào checkpoint `.pt` các metadata: `run_name` (mặc định `'default'`), `seed`, `epochs`, `batch_size`, `lr`, `freeze_backbone`, `max_train_samples`, `train_samples`, `val_samples`. Khi `evaluate`, ưu tiên đọc `run_name` từ metadata checkpoint (chỉ fallback tên thư mục cha khi checkpoint cũ chưa có field này, đồng thời chuẩn hóa ký tự không hợp lệ thành `_` để không crash nếu checkpoint được di chuyển sang thư mục có dấu cách). Lưu `experiment_name = f"{backbone}_{split_version}_{run_name}"` và ghi đầy đủ siêu tham số + `train_split_version` + `report_json` + `report_markdown` vào `model_experiments.hyperparams_json`.
   - **BR-08b (Cố định seed & log đầy đủ chỉ số):** `train` hỗ trợ tham số `--seed` (mặc định `42` theo `configs/default.yaml`), thiết lập cố định `random.seed`, `np.random.seed`, `torch.manual_seed` (và `torch.cuda.manual_seed_all` nếu có CUDA) + `torch.Generator` cho `DataLoader` shuffle. Mỗi epoch in đầy đủ `loss`, `val_acc`, `val_recall`, `val_spec`, `val_f1`.
   - **BR-08c (Đánh giá `external_test` xuyên phiên bản split):**
     - Với `--eval-split test`: giữ nguyên ràng buộc `state['split_version'] == split_version`.
     - Với `--eval-split external_test`: **cho phép** `state['split_version'] != split_version` (để checkpoint đã train trên `v1_full` có thể đánh giá trực tiếp trên Gold Set `v2_gold` mà không phải train lại), bắt buộc kiểm tra 2 điều kiện an toàn: (1) khớp `rule_version`, và (2) **0** `image_id` trong `external_test.csv` xuất hiện trong `train.csv` của `state['split_version']` (nếu có trùng → báo `ValueError`).

---

## 4. CẤU TRÚC KỸ THUẬT DỰ KIẾN

### 4.1. Thiết kế Cơ sở dữ liệu MySQL (`its_db`)

```sql
-- 1. Danh mục camera [ĐÃ CẬP NHẬT THEO REVIEW: khóa duy nhất theo (dataset_source, camera_code)]
CREATE TABLE IF NOT EXISTS cameras (
    camera_id INT AUTO_INCREMENT PRIMARY KEY,
    camera_code VARCHAR(64) NOT NULL,
    dataset_source ENUM('archive_daytime', 'archive_nighttime', 'image_ds') NOT NULL,
    location_name VARCHAR(255) NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_camera_source (dataset_source, camera_code)
);

-- 2. Metadata & chất lượng hình ảnh [ĐÃ CẬP NHẬT THEO REVIEW: bổ sung autolabel_done]
CREATE TABLE IF NOT EXISTS images (
    image_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    file_path VARCHAR(512) NOT NULL UNIQUE,
    file_name VARCHAR(255) NOT NULL,
    file_hash_sha256 CHAR(64) NOT NULL,
    dataset_source ENUM('archive_daytime', 'archive_nighttime', 'image_ds') NOT NULL,
    camera_id INT NOT NULL,
    base_frame_id VARCHAR(255) NOT NULL,
    is_augmented TINYINT(1) NOT NULL DEFAULT 0,
    is_representative TINYINT(1) NOT NULL DEFAULT 1,
    autolabel_done TINYINT(1) NOT NULL DEFAULT 0,
    lighting_condition ENUM('daytime', 'nighttime', 'unknown') NOT NULL,
    width INT NULL,
    height INT NULL,
    blur_score DOUBLE NULL,
    brightness_mean DOUBLE NULL,
    quality_status ENUM('valid', 'corrupt', 'blurry', 'duplicate', 'excluded') NOT NULL DEFAULT 'valid',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_images_source_quality (dataset_source, quality_status),
    INDEX idx_images_camera_base (camera_id, base_frame_id),
    INDEX idx_images_hash (file_hash_sha256),
    CONSTRAINT fk_images_camera FOREIGN KEY (camera_id) REFERENCES cameras(camera_id)
);

-- 3. Từ điển 4 lớp phương tiện chuẩn
CREATE TABLE IF NOT EXISTS vehicle_classes (
    class_id TINYINT PRIMARY KEY,
    class_name VARCHAR(32) NOT NULL UNIQUE,
    pcu_weight DOUBLE NOT NULL
);
-- Seed mặc định: (0,'motorbike',0.25), (1,'car',1.0), (2,'bus',2.0), (3,'truck',2.5)

-- 4. Nhãn Tầng 1: Bounding box phương tiện (YOLO chuẩn hóa)
CREATE TABLE IF NOT EXISTS vehicle_annotations (
    annotation_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    image_id BIGINT NOT NULL,
    class_id TINYINT NOT NULL,
    x_center DOUBLE NOT NULL,
    y_center DOUBLE NOT NULL,
    width DOUBLE NOT NULL,
    height DOUBLE NOT NULL,
    confidence DOUBLE NULL,
    source ENUM('yolo_archive', 'yolo_auto', 'manual') NOT NULL,
    is_valid TINYINT(1) NOT NULL DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_ann_image (image_id),
    INDEX idx_ann_class (class_id),
    CONSTRAINT fk_ann_image FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE,
    CONSTRAINT fk_ann_class FOREIGN KEY (class_id) REFERENCES vehicle_classes(class_id)
);

-- 5. Nhãn Tầng 2: Nhãn ùn tắc cấp ảnh
CREATE TABLE IF NOT EXISTS congestion_labels (
    label_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    image_id BIGINT NOT NULL,
    rule_version VARCHAR(64) NOT NULL,
    motorbike_count INT NOT NULL DEFAULT 0,
    car_count INT NOT NULL DEFAULT 0,
    bus_count INT NOT NULL DEFAULT 0,
    truck_count INT NOT NULL DEFAULT 0,
    total_vehicles INT NOT NULL DEFAULT 0,
    pcu_score DOUBLE NOT NULL DEFAULT 0.0,
    bbox_area_ratio DOUBLE NOT NULL DEFAULT 0.0,
    congestion_binary TINYINT(1) NOT NULL,
    congestion_level TINYINT NOT NULL,
    label_source ENUM('rule_auto', 'manual_verified') NOT NULL DEFAULT 'rule_auto',
    verified_by VARCHAR(64) NULL,
    verified_at TIMESTAMP NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_label_image_rule (image_id, rule_version),
    INDEX idx_label_rule_bin (rule_version, congestion_binary),
    CONSTRAINT fk_label_image FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

-- 6. Phiên bản chia tập dữ liệu Train/Val/Test
CREATE TABLE IF NOT EXISTS dataset_splits (
    split_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    split_version VARCHAR(64) NOT NULL,
    image_id BIGINT NOT NULL,
    split_name ENUM('train', 'val', 'test', 'external_test') NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_split_ver_image (split_version, image_id),
    INDEX idx_split_ver_name (split_version, split_name),
    CONSTRAINT fk_split_image FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

-- 7. Nhật ký thực nghiệm mô hình học sâu
CREATE TABLE IF NOT EXISTS model_experiments (
    experiment_id INT AUTO_INCREMENT PRIMARY KEY,
    experiment_name VARCHAR(128) NOT NULL,
    backbone VARCHAR(64) NOT NULL,
    split_version VARCHAR(64) NOT NULL,
    rule_version VARCHAR(64) NOT NULL,
    hyperparams_json JSON NOT NULL,
    eval_split VARCHAR(32) NOT NULL DEFAULT 'test',
    accuracy DOUBLE NULL,
    recall_sensitivity DOUBLE NULL,
    specificity DOUBLE NULL,
    precision_score DOUBLE NULL,
    f1_score DOUBLE NULL,
    roc_auc DOUBLE NULL,
    confusion_matrix_json JSON NULL,
    breakdown_json JSON NULL,
    checkpoint_path VARCHAR(512) NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 4.2. Cấu trúc thư mục mã nguồn dự kiến

```text
d:\Master\ITS\
├── .env.example                    # Mẫu cấu hình MySQL (DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME)
├── .gitignore                      # Bỏ qua .env, data/, outputs/, __pycache__/, *.pt
├── requirements.txt                # Danh sách phụ thuộc tối giản
├── configs/
│   └── default.yaml                # Tham số quality filter, PCU weights, split ratios, model hyperparams
├── sql/
│   └── schema.sql                  # DDL khởi tạo 7 bảng MySQL + seed vehicle_classes
├── src/
│   ├── __init__.py
│   ├── config.py                   # Load .env + YAML config
│   ├── db.py                       # Connection pool/helper pymysql, batch insert, init_db
│   ├── data/
│   │   ├── __init__.py
│   │   ├── ingest.py               # Quét ảnh, quality metrics, parse YOLO archive -> MySQL
│   │   ├── autolabel_ds.py         # Auto-prelabel tập image/ds bằng ultralytics YOLO + export/import CSV review
│   │   ├── labeling.py             # Tính PCU, union bbox_area_ratio, gán congestion_labels (Tầng 2)
│   │   └── split_export.py         # Anti-leakage group split -> dataset_splits + export CSV manifests
│   ├── models/
│   │   ├── __init__.py
│   │   ├── dataset.py              # PyTorch Dataset đọc manifest CSV, resize 224x224, transforms
│   │   ├── cnn.py                  # Backbone Transfer Learning (mobilenet_v3_small, resnet18)
│   │   ├── metrics.py              # Tính Accuracy, Recall, Specificity, Precision, F1, ROC-AUC, CM (thuần numpy)
│   │   ├── train.py                # Vòng lặp train/val, pos_weight, checkpoint best_model.pt
│   │   ├── evaluate.py             # Đánh giá trên test/external_test, breakdown ngày/đêm, ghi MySQL & JSON report
│   │   └── predict.py              # Suy luận 1 ảnh hoặc thư mục ảnh bằng checkpoint đã train
│   └── cli.py                      # Entry point thống nhất: python -m src.cli <subcommand> [options]
├── data/
│   ├── archive/                    # READ-ONLY (daytime, nighttime)
│   ├── image/ds/                   # READ-ONLY (339 ảnh thực tế)
│   └── processed/                  # Manifests CSV, review CSVs (sinh tự động)
└── outputs/
    ├── checkpoints/                # best_model.pt
    └── reports/                    # eval_report.json, eval_report.md, eda_summary.json
```

### 4.3. Giao diện CLI thống nhất (`python -m src.cli ...`)
Codex cần triển khai các subcommand rõ ràng, có hỗ trợ `--limit` (cho kiểm thử nhanh trên local) và log tiến trình:
1. `python -m src.cli init-db` — Khởi tạo database & 7 bảng + seed `vehicle_classes`.
2. `python -m src.cli ingest [--limit-per-source N]` — Nạp metadata ảnh & nhãn YOLO Tầng 1 vào MySQL (idempotent).
3. `python -m src.cli autolabel-ds [--weights yolo11n.pt] [--conf 0.25] [--limit N]` — Chạy YOLO gán nhãn bán tự động cho `data/image/ds`.
4. `python -m src.cli compute-labels [--rule-version v1_pcu_area]` — Tính PCU, diện tích & gán nhãn ùn tắc Tầng 2.
5. `python -m src.cli export-review --output data/processed/review_sample.csv [--limit 300]` và `import-review --input <csv> --reviewer <name>` — Xuất/nhập nhãn kiểm duyệt thủ công (`manual_verified`).
6. `python -m src.cli split-export --split-version v1_group_frame [--strategy group_frame|group_camera] [--rule-version v1_pcu_area]` — Tạo split chống data leakage và xuất CSV manifests.
7. `python -m src.cli train --split-version v1_group_frame [--backbone mobilenet_v3_small] [--epochs 5] [--batch-size 32] [--max-train-samples N] [--freeze-backbone] [--run-name <name>] [--seed 42]` — Huấn luyện CNN (`--run-name` tách biệt thư mục checkpoint và chống ghi đè; `--seed` đảm bảo tái lập). `[ĐÃ CẬP NHẬT THEO REVIEW]`
8. `python -m src.cli evaluate --checkpoint outputs/checkpoints/.../best_model.pt --split-version v1_group_frame [--eval-split test]` — Đánh giá mô hình và lưu kết quả vào `model_experiments`.
9. `python -m src.cli predict --checkpoint <path> --image <img_or_dir>` — Dự đoán ùn tắc cho ảnh đầu vào.

---

## 5. TIÊU CHÍ NGHIỆM THU (ACCEPTANCE CRITERIA - AC)

Antigravity sẽ chạy kiểm thử trực tiếp trên máy local ở Giai đoạn C theo các tiêu chí sau:

| Mã AC | Hạng mục | Kịch bản kiểm thử (Test Case) | Kết quả kỳ vọng (Pass Criteria) |
| :--- | :--- | :--- | :--- |
| **AC-01** | **Khởi tạo MySQL** | Chạy `python -m src.cli init-db` với cấu hình `.env` kết nối `MySQL80` local. | Exit code `0`. Database `its_db` có đủ 7 bảng đúng schema; bảng `vehicle_classes` có đủ 4 dòng `(0..3)` với trọng số PCU đúng; chạy lại lần 2 không báo lỗi (idempotent). |
| **AC-02** | **Nạp dữ liệu & Chuẩn hóa lớp** | Chạy `python -m src.cli ingest --limit-per-source 200` (sau đó test chạy lại lần 2). | Exit code `0`. Ảnh từ cả 3 nguồn được nạp vào `images`; `archive/nighttime` class `4..7` được chuẩn hóa 100% về `0..3` trong `vehicle_annotations` (không tồn tại `class_id > 3`); không tạo bản ghi trùng khi chạy lại lần 2; thư mục `data/archive` và `data/image/ds` không bị thay đổi file gốc. |
| **AC-03** | **Auto-prelabel `image/ds`** | Chạy `python -m src.cli autolabel-ds --limit 20`. | Exit code `0`. Các ảnh `image/ds` được nhận diện xe và ghi vào `vehicle_annotations` với `source = 'yolo_auto'` và `class_id` thuộc `{0, 1, 2, 3}`. |
| **AC-04** | **Gán nhãn ùn tắc Tầng 2** | Chạy `python -m src.cli compute-labels --rule-version v1_pcu_area`. | Exit code `0`. Bảng `congestion_labels` có bản ghi cho ảnh hợp lệ; `pcu_score >= 0`, `0 <= bbox_area_ratio <= 1.0`, `congestion_binary` thuộc `{0, 1}`, `congestion_level` thuộc `{0, 1, 2}` và cả 2 lớp `0` và `1` đều có dữ liệu. |
| **AC-05** | **Quy trình kiểm duyệt thủ công** | Chạy `export-review`, sửa 5 dòng thành nhãn thủ công rồi chạy `import-review`, sau đó chạy lại `compute-labels`. | 5 ảnh cập nhật `label_source = 'manual_verified'` trong MySQL và **không bị ghi đè** khi chạy lại `compute-labels`. |
| **AC-06** | **Chia tập chống Data Leakage** | Chạy `python -m src.cli split-export --split-version v1_test --strategy group_frame`. | Exit code `0`. Xuất đủ `train.csv`, `val.csv`, `test.csv` (và `external_test.csv` cho `image/ds`). Truy vấn kiểm tra SQL xác nhận: **0** `base_frame_id` trùng lặp giữa `train`, `val` và `test`; không có ảnh `image/ds` nằm trong `train`. |
| **AC-07** | **Huấn luyện CNN trên CPU local** | Chạy `python -m src.cli train --split-version v1_test --backbone mobilenet_v3_small --epochs 2 --batch-size 16 --max-train-samples 120`. | Exit code `0`. Hoàn thành ổn định trên CPU local không tràn RAM/crash; sinh file `best_model.pt` và log loss/metrics qua từng epoch. |
| **AC-08** | **Đánh giá & Ghi log thực nghiệm** | Chạy `python -m src.cli evaluate --checkpoint <best_model.pt> --split-version v1_test`. | Exit code `0`. Xuất báo cáo JSON & Markdown chứa đủ: `Accuracy`, `Recall (Sensitivity)`, `Specificity`, `Precision`, `F1`, `ROC-AUC`, `Confusion Matrix` và bảng tách riêng `daytime` vs `nighttime`; có bản ghi tương ứng được lưu vào bảng `model_experiments` trong MySQL. |
| **AC-09** | **Suy luận ảnh mới (Inference)** | Chạy `python -m src.cli predict --checkpoint <best_model.pt> --image data/image/ds/000032.png`. | Exit code `0`. In ra nhãn dự đoán (`congested` hoặc `non_congested`) cùng xác suất trong `[0.0, 1.0]`. |
| **AC-10** | **Kiểm thử đơn vị Metrics** | Chạy test kiểm chứng hàm tính `metrics.py` trên confusion matrix giả lập (bao gồm trường hợp biên chia cho 0 như `TP+FN=0` hoặc `TN+FP=0`). | Các chỉ số `Accuracy`, `Recall`, `Specificity` khớp chính xác công thức toán học và xử lý an toàn trường hợp mẫu số bằng 0 (không crash `ZeroDivisionError`). |
| **AC-11** | **Truy vết siêu tham số & `run_name` (Vòng 2)** | Train với `--run-name qa_meta_01 --seed 42 --epochs 1 --batch-size 16 --max-train-samples 32 --freeze-backbone`, sau đó copy `best_model.pt` sang thư mục tạm có dấu cách rồi chạy `evaluate`. | Checkpoint `.pt` chứa đủ `run_name`, `seed`, `epochs`, `batch_size`, `lr`, `freeze_backbone`, `max_train_samples`. `evaluate` chạy thành công không lỗi `safe_version`, `report_stem` dùng `qa_meta_01`, bảng `model_experiments` lưu `experiment_name` có `qa_meta_01` và `hyperparams_json` chứa đủ siêu tham số. |
| **AC-12** | **Tái lập seed & log epoch (Vòng 2)** | Chạy `train` với `--seed 42` và kiểm tra stdout từng epoch. | Stdout in đủ `loss`, `val_acc`, `val_recall`, `val_spec`, `val_f1`. Unit test xác nhận chạy lại cùng seed cho khởi tạo/thứ tự batch nhất quán. |
| **AC-13** | **Đánh giá chéo `external_test` (Vòng 2)** | Dùng checkpoint train trên `split_a` chạy `evaluate --split-version split_b --eval-split external_test` (2 trường hợp: không trùng ảnh với `train` của `split_a`, và cố tình chèn 1 `image_id` trùng). | Trường hợp không trùng: đánh giá thành công, ghi rõ `train_split_version=split_a` và `eval_split_version=split_b`. Trường hợp có trùng `image_id` với `train`: từ chối bằng `ValueError`. Với `--eval-split test` khác split vẫn bị chặn như cũ. |

---

## 6. LỘ TRÌNH MỞ RỘNG CHO HỌC PHẦN NÂNG CAO (FUTURE-PROOFING)

Kiến trúc trong đặc tả này được thiết kế sẵn để tái sử dụng trực tiếp ở học phần nâng cao mà không cần làm lại dữ liệu:
1. **Multi-class Congestion (3 mức độ):** Bảng `congestion_labels` đã lưu sẵn `congestion_level (0, 1, 2)`.
2. **Object Detection & Tracking nâng cao:** Bảng `vehicle_annotations` lưu chuẩn 4 lớp thống nhất -> dễ dàng export sang định dạng YOLO để fine-tune YOLOv11/RT-DETR riêng cho giao thông Việt Nam (ngày & đêm).
3. **Hybrid / Multi-modal Model:** Có thể kết hợp embedding từ CNN với các đặc trưng lưu lượng theo chuỗi thời gian (LSTM/Transformer trên chuỗi frame cùng `camera_id`) nhờ cột `camera_id` và `base_frame_id` đã được chuẩn hóa trong MySQL.
