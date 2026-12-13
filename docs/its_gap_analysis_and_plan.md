# Phân Tích Lỗ Hổng & Kế Hoạch Triển Khai Dự Án ITS (Nhận Biết Kẹt Xe Qua Ảnh & Video)

Tài liệu này phân tích hiện trạng dự án tại `d:\Master\ITS` so với yêu cầu nghiệp vụ **nhận biết kẹt xe qua video hoặc ảnh**, đề xuất các **mô hình mã nguồn mở đã triển khai thành công**, và lập **kế hoạch dự án chi tiết** theo từng giai đoạn.

---

## 1. Đánh giá hiện trạng dự án ITS

Qua rà soát toàn bộ đặc tả ([01-plan-and-spec.md](file:///d:/Master/ITS/.ai-workflow/01-plan-and-spec.md)), báo cáo QA ([03-qa-report.md](file:///d:/Master/ITS/.ai-workflow/03-qa-report.md)), schema CSDL ([schema.sql](file:///d:/Master/ITS/sql/schema.sql)) và mã nguồn trong `src/`, dự án hiện đã hoàn thiện tốt **nền tảng dữ liệu ảnh tĩnh**:

| Hạng mục | Hiện trạng đã đạt được | Tệp nguồn chính |
| :--- | :--- | :--- |
| **Kho dữ liệu & MySQL** | Đã có 7 bảng chuẩn hóa trong `its_db`, nạp `49,609` ảnh (`15,396` daytime, `33,874` nighttime, `339` `image/ds`), chuẩn hóa 8 lớp về 4 lớp (`motorbike`, `car`, `bus`, `truck`) và chống Data Leakage theo `base_frame_id`. | [schema.sql](file:///d:/Master/ITS/sql/schema.sql), [ingest.py](file:///d:/Master/ITS/src/data/ingest.py), [split_export.py](file:///d:/Master/ITS/src/data/split_export.py) |
| **Gán nhãn 2 tầng & Review UI** | Đã có `yolo11n.pt` auto-label cho `image/ds` (`3,556` bbox), quy tắc `v1_pcu_area` tính PCU + union `bbox_area_ratio`, và Web UI kiểm duyệt nội bộ ở port `8765`. | [autolabel_ds.py](file:///d:/Master/ITS/src/data/autolabel_ds.py), [labeling.py](file:///d:/Master/ITS/src/data/labeling.py), [server.py](file:///d:/Master/ITS/src/review/server.py) |
| **Mô hình & Suy luận** | Có pipeline huấn luyện CNN nhị phân (`mobilenet_v3_small`/`resnet18`/`efficientnet_b0`) và CLI dự đoán ảnh tĩnh. | [cnn.py](file:///d:/Master/ITS/src/models/cnn.py), [train.py](file:///d:/Master/ITS/src/models/train.py), [predict.py](file:///d:/Master/ITS/src/models/predict.py) |

> [!WARNING]
> **Hiệu năng mô hình hiện tại chưa đạt yêu cầu triển khai:** Kết quả đánh giá trong [v1_full_test.md](file:///d:/Master/ITS/outputs/reports/v1_full_test.md) cho thấy `Accuracy = 59.8%`, `Recall = 42.9%`, `Precision = 20.6%`, `F1 = 27.8%`, `ROC-AUC = 0.551` (ban ngày chỉ đạt `ROC-AUC = 0.535`). Nguyên nhân chính là mô hình CNN thuần bị thu nhỏ ảnh về `224×224` làm mất chi tiết xe máy/xe nhỏ và chưa được train full/tối ưu.

---

## 2. Phân tích lỗ hổng: Project đang thiếu gì, cần bổ sung gì?

Đối chiếu với nghiệp vụ **nhận biết kẹt xe qua video hoặc ảnh**, hệ thống hiện tại còn thiếu **6 mảng cốt lõi**:

### 2.1. Thiếu hoàn toàn nhánh xử lý Video & Đặc trưng Thời gian (Temporal / Motion)
- **Chưa có đầu vào Video/Stream:** Toàn bộ mã nguồn hiện chỉ đọc ảnh tĩnh (`PIL.Image`), chưa có pipeline đọc `.mp4`, `.avi`, `.mkv` hoặc luồng RTSP qua OpenCV (`cv2.VideoCapture`).
- **Chưa có theo dõi đa đối tượng (Multi-Object Tracking — MOT):** Ảnh tĩnh chỉ phản ánh *mật độ (density)*, không đo được *vận tốc (speed)* và *thời gian dừng (dwell time)*. Thiếu tracking khiến hệ thống **không phân biệt được**:
  - Đường đông xe nhưng đang lưu thông nhanh (*high-density free flow*) với kẹt xe thực sự (*stop-and-go / gridlock*).
  - Xe dừng chờ đèn đỏ 25–45 giây với ùn tắc kéo dài nhiều phút.
- **Thiếu bộ lọc làm mượt theo thời gian (Temporal Smoothing / Hysteresis):** Nếu chấm điểm từng khung hình rời rạc trên video, trạng thái kẹt xe sẽ bị nhấp nháy liên tục. Cần cửa sổ trượt (sliding window 10–30 giây) và ngưỡng duy trì liên tục để phát hiện sự kiện kẹt xe ổn định.

### 2.2. Thiếu vùng quan tâm lòng đường (ROI — Region of Interest)
- Hiện tại [labeling.py](file:///d:/Master/ITS/src/data/labeling.py) tính `bbox_area_ratio` trên **toàn bộ diện tích khung ảnh** (bao gồm cả trời, tòa nhà, vỉa hè, bãi đỗ xe và làn ngược chiều).
- Với các camera đặt góc cao hoặc xa, mặt đường chỉ chiếm 20–30% khung hình nên ngưỡng cố định `min_area = 0.18` trong [default.yaml](file:///d:/Master/ITS/configs/default.yaml) rất dễ bỏ sót kẹt xe (False Negative).
- **Cần bổ sung:**
  - Hỗ trợ vẽ/lưu đa giác **ROI lòng đường (Polygon Zone)** theo từng camera hoặc từng làn đường.
  - Hỗ trợ **tự động tách mặt đường (Auto Road Segmentation)** khi người dùng tải lên ảnh/video từ camera mới chưa được cấu hình ROI.

### 2.3. Mô hình nhận diện xe chưa tối ưu cho giao thông Việt Nam & ban đêm
- [autolabel_ds.py](file:///d:/Master/ITS/src/data/autolabel_ds.py) đang dùng `yolo11n.pt` pretrained gốc trên tập COCO:
  - Dễ bỏ sót xe máy dày đặc, xe ở xa hoặc bị che khuất một phần.
  - Độ chính xác giảm mạnh vào ban đêm do lóa đèn pha và thiếu sáng.
  - Dự án đang có sẵn `49,270` ảnh giao thông ngày/đêm kèm `366,906` bounding box trong `data/archive`, nhưng **chưa tận dụng để fine-tune mô hình phát hiện xe (Detector)**.

### 2.4. Kiến trúc phân loại kẹt xe yếu & thiếu khả năng giải thích (Explainability)
- [predict.py](file:///d:/Master/ITS/src/models/predict.py) hiện chỉ đưa ảnh resize `224×224` vào CNN và trả ra 1 xác suất nhị phân (`congested` / `non_congested`), không khai thác được cột 3 mức độ `congestion_level` (`0: Thông thoáng`, `1: Đông đúc`, `2: Kẹt xe`) đã có trong DB.
- Không trả về các chỉ số giải thích nghiệp vụ: số lượng từng loại xe, điểm PCU, % chiếm dụng lòng đường, vận tốc tương đối, hay tỷ lệ xe đứng yên.
- **Cần bổ sung:** Chuyển sang **Kiến trúc Lai (Hybrid Congestion Engine)** kết hợp kết quả Detector/Tracker (đặc trưng định lượng có thể giải thích) với bộ phân loại ML/DL.

### 2.5. Thiếu giao diện suy luận trực quan & REST API cho người dùng cuối
- [server.py](file:///d:/Master/ITS/src/review/server.py) hiện chỉ phục vụ gán nhãn nội bộ từ DB.
- **Cần bổ sung:**
  - Giao diện Web (hoặc API + Web UI) cho phép **upload ảnh hoặc video** trực tiếp.
  - Xuất **ảnh/video đã vẽ trực quan (Annotated Output)**: Bounding box theo loại xe, Track ID, vùng ROI, bảng HUD hiển thị số xe / PCU / % độ phủ / vận tốc / mức kẹt xe (Xanh – Vàng – Đỏ).
  - Xuất **biểu đồ diễn biến theo thời gian** (Timeline Chart) và danh sách các đoạn thời gian xảy ra kẹt xe trong video.

### 2.6. Thiếu tập dữ liệu Video kiểm thử, Gold Set & Mở rộng CSDL
- **Dữ liệu:** Thư mục `data/` hiện chưa có bộ video test đa kịch bản (thông thoáng, đông chạy nhanh, dừng đèn đỏ, kẹt xe ban ngày, kẹt xe ban đêm). Tập `image/ds` (339 ảnh) cũng cần hoàn tất kiểm duyệt thủ công để tạo Gold Set `manual_verified`.
- **CSDL MySQL:** [schema.sql](file:///d:/Master/ITS/sql/schema.sql) chưa có bảng lưu cấu hình `ROI / Calibration` của camera, và chưa có bảng lưu `inference_jobs` / `congestion_events` (lịch sử phân tích ảnh & mốc thời gian kẹt xe trong video).
- **Hiệu năng CPU local:** Máy local chạy CPU-only (Intel UHD Graphics 620), cần tích hợp xuất mô hình sang **ONNX Runtime / OpenVINO** để tăng tốc suy luận video 2–4 lần và hỗ trợ xử lý theo `frame_stride` (ví dụ 3–5 FPS thay vì 30 FPS).

---

## 3. Đề xuất các mô hình mã nguồn mở đã triển khai thành công

Toàn bộ stack dưới đây đều là **mã nguồn mở (MIT/Apache-2.0/AGPL)**, đã được kiểm chứng rộng rãi trong các hệ thống ITS thực tế và tương thích trực tiếp với môi trường PyTorch/Ultralytics sẵn có của dự án.

### 3.1. Nhóm mô hình Nhận diện phương tiện (Vehicle Detection)
| Mô hình / Thư viện | Giấy phép | Ưu điểm đã kiểm chứng trong ITS | Vai trò đề xuất trong dự án |
| :--- | :--- | :--- | :--- |
| **Ultralytics YOLO11 (`yolo11s` / `yolo11m`)** | AGPL-3.0 | Đã cài sẵn `ultralytics` trong dự án. Cân bằng tốt nhất giữa độ chính xác và tốc độ, hỗ trợ xuất **OpenVINO / ONNX** chạy mượt trên CPU Intel. | **Detector chính** cho cả Ảnh và Video. Fine-tune trên `49,270` ảnh `archive` (4 lớp chuẩn Việt Nam, ngày + đêm). |
| **RT-DETR (`rtdetr-l`)** *(Ultralytics)* | Apache-2.0 / AGPL | Kiến trúc Transformer đầu-cuối không cần NMS, giảm mạnh lỗi sót xe khi xe máy/ô tô chồng lấp dày đặc. | **Detector chất lượng cao** cho chế độ Ảnh tĩnh (hoặc khi chạy trên GPU) và dùng để đối chiếu benchmark. |
| **SAHI (Slicing Aided Hyper Inference)** | MIT | Cắt ảnh độ phân giải cao thành các lát nhỏ có chồng lấp rồi gộp box -> tăng mạnh Recall với xe máy nhỏ ở xa. | Tùy chọn bật cho **chế độ Ảnh độ phân giải cao** (`1080p`/`4K`) có nhiều phương tiện nhỏ. |

### 3.2. Nhóm mô hình Theo dõi xe & Phân tích Video (Tracking & Spatial Analytics)
| Mô hình / Thư viện | Giấy phép | Ưu điểm đã kiểm chứng trong ITS | Vai trò đề xuất trong dự án |
| :--- | :--- | :--- | :--- |
| **ByteTrack** *(tích hợp sẵn trong Ultralytics & Supervision)* | MIT | Thuật toán MOT tiêu chuẩn công nghiệp cho giao thông: tốc độ cực nhanh, giữ ID ổn định khi xe bị che khuất nhờ ghép cả detection điểm tin cậy thấp. | **Tracker mặc định** cho Video trên CPU local để tính vận tốc tương đối, tỷ lệ xe dừng (`stopped_ratio`) và `dwell_time`. |
| **BoT-SORT** *(tích hợp sẵn trong Ultralytics)* | MIT | Bổ sung bù chuyển động camera (CMC), ổn định hơn ByteTrack với camera ngoài trời bị rung gió. | **Tracker nâng cao** cho các video quay tay hoặc camera rung. |
| **Roboflow `supervision`** | MIT | Bộ công cụ ITS mã nguồn mở chuẩn hóa: `PolygonZone` (ROI lòng đường), `LineZone` (đếm lưu lượng), `ViewTransformer` (quy đổi tọa độ phối cảnh sang m/s hoặc km/h), bộ vẽ overlay đẹp. | Xử lý hình học ROI, đếm lưu lượng qua vạch, ước lượng tốc độ và render ảnh/video đầu ra. |

### 3.3. Nhóm mô hình Phân đoạn mặt đường tự động (Auto-ROI cho camera mới)
| Mô hình | Nguồn mở | Vai trò đề xuất |
| :--- | :--- | :--- |
| **SegFormer-B0 (`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`)** | HuggingFace (Apache-2.0) | Tự động trích xuất mask mặt đường (`road`) khi người dùng upload ảnh/video mới chưa vẽ sẵn đa giác ROI (chỉ cần chạy 1 lần trên frame đầu của video). |

### 3.4. Nhóm mô hình Nhận diện / Phân loại Kẹt xe (Traffic Congestion Recognition)
Thay vì phụ thuộc duy nhất vào CNN `224×224`, áp dụng **mô hình lai (Hybrid)** đã chứng minh hiệu quả cao trong các hệ thống giám sát giao thông:

1. **Bộ phân loại dựa trên đặc trưng giao thông — `LightGBM` / `XGBoost` (Mô hình chính cho Ảnh & Video):**
   - **Đặc trưng đầu vào (Ảnh):** `[motorbike_cnt, car_cnt, bus_cnt, truck_cnt, total_vehicles, pcu_score, roi_occupancy, mean_bbox_area, spatial_density_std, lighting_condition]`.
   - **Đặc trưng bổ sung (Video theo cửa sổ trượt 15–30s):** `[norm_mean_speed, p25_speed, stopped_vehicle_ratio, avg_dwell_time, flow_rate_per_min, occupancy_trend]`.
   - **Ưu điểm:** Không bị mất chi tiết khi resize ảnh, suy luận < 2ms trên CPU, giải thích được trọng số từng yếu tố (Feature Importance / SHAP), xuất được cả **3 mức độ** (`0: Thông thoáng`, `1: Đông đúc`, `2: Kẹt xe`).
2. **Mô hình phân loại ảnh mã nguồn mở — `ConvNeXt-Tiny` / `EfficientNet-B2` (`timm`, pretrained ImageNet + fine-tune ở độ phân giải `384×384`):**
   - Làm nhánh bổ trợ (Ensemble với LightGBM) cho chế độ **Ảnh tĩnh** nhằm bắt các tín hiệu ngữ cảnh toàn cục (đèn phanh dày đặc vào ban đêm, hàng xe nối dài) và so sánh khoa học với baseline `mobilenet_v3_small` cũ.
3. **Bộ luật giao thông chuẩn hóa (HCM Level of Service + Hysteresis) cho Video:**
   - Kết hợp chỉ số mật độ (`roi_occupancy`, `pcu_density`) và động học (`stopped_ratio`, `norm_speed`) qua cửa sổ thời gian tối thiểu `T_min` giây (mặc định 30–45s để loại trừ nhiễu dừng đèn đỏ).

---

## 4. Kiến trúc hệ thống mục tiêu (Target Architecture)

```mermaid
flowchart TD
    IN["Đầu vào: Ảnh (.jpg/.png) hoặc Video (.mp4/.avi/RTSP)"] --> MODE{"Loại đầu vào?"}

    MODE -->|"Ảnh tĩnh"| IMG_ROI["ROI Manager<br/>Polygon ROI hoặc Auto Road Mask (SegFormer)"]
    MODE -->|"Video / Stream"| VID_DEC["Frame Sampler (3-5 FPS)<br/>+ ROI Manager"]

    IMG_ROI --> DET_I["Vehicle Detector<br/>Fine-tuned YOLO11s / RT-DETR (+SAHI tùy chọn)"]
    DET_I --> FEAT_I["Trích xuất đặc trưng ảnh<br/>PCU, Vehicle Counts, ROI Occupancy, Spatial Density"]
    FEAT_I --> CLS_I["Hybrid Congestion Classifier<br/>LightGBM + ConvNeXt-Tiny (Ensemble)"]
    CLS_I --> OUT_I["Kết quả Ảnh<br/>3 mức kẹt xe + Xác suất + Annotated Image + JSON"]

    VID_DEC --> DET_V["Vehicle Detector + Tracker<br/>YOLO11s (ONNX/OpenVINO) + ByteTrack / BoT-SORT"]
    DET_V --> MOT_V["Phân tích động học (Supervision)<br/>Vận tốc chuẩn hóa, Stopped Ratio, Dwell Time, Flow Rate"]
    MOT_V --> WIN_V["Sliding Window (15-30s) + Hysteresis<br/>Lọc nhiễu đèn đỏ & làm mượt trạng thái"]
    WIN_V --> CLS_V["Video Congestion Classifier<br/>LightGBM / LoS Rules (3 mức)"]
    CLS_V --> OUT_V["Kết quả Video<br/>Annotated Video + Timeline Chart + Congestion Events"]

    OUT_I --> DB[("MySQL its_db<br/>Lưu lịch sử, sự kiện, ROI, thực nghiệm")]
    OUT_V --> DB
    DB --> UI["Web App & REST API (FastAPI)<br/>Upload Ảnh/Video, Vẽ ROI, Dashboard Giám Sát"]
```

---

## 5. Kế hoạch triển khai chi tiết dự án (6 Giai đoạn)

Kế hoạch được thiết kế phù hợp cho **1 kỹ sư / học viên cao học** chạy phát triển trên **Windows CPU local** (khuyến nghị dùng Google Colab / Kaggle GPU miễn phí cho bước fine-tune YOLO11s & ConvNeXt ở Giai đoạn 2 và 4 để tiết kiệm thời gian).

### Tổng quan lộ trình

| Giai đoạn | Mục tiêu chính | Thời lượng dự kiến | Sản phẩm đầu ra (Deliverables) |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Chuẩn hóa Gold Set, thu thập Video Test & mở rộng MySQL | Tuần 1 (5–7 ngày) | Gold Set `v2_gold`, 10–15 video benchmark, `schema_v2.sql` |
| **Phase 2** | Nâng cấp Vehicle Detector & quản lý ROI lòng đường | Tuần 2 (7 ngày) | `yolo11s_vn_traffic.pt/.onnx`, module ROI + Auto Road Mask |
| **Phase 3** | Xây dựng Pipeline Video Tracking & Động học giao thông | Tuần 3–4 (10 ngày) | Module `src/video/` (ByteTrack, vận tốc, `stopped_ratio`, hysteresis) |
| **Phase 4** | Xây dựng Hybrid Congestion Engine (Ảnh & Video, 3 mức) | Tuần 4–5 (7 ngày) | `LightGBM` + `ConvNeXt` ensemble, `predict-image`, `predict-video` |
| **Phase 5** | Xây dựng Web UI & REST API suy luận trực quan | Tuần 5–6 (7–10 ngày) | FastAPI backend, Web UI upload Ảnh/Video, vẽ ROI, Timeline chart |
| **Phase 6** | Kiểm thử toàn diện, tối ưu CPU & hoàn thiện báo cáo | Tuần 6–7 (5–7 ngày) | Bộ test E2E, benchmark so sánh mô hình, tài liệu luận văn/đồ án |

---

### Chi tiết từng giai đoạn

#### Phase 1: Chuẩn hóa dữ liệu Gold Set, Video Test & Mở rộng CSDL (Tuần 1)
1. **Hoàn thiện Gold Set cho ảnh thực tế (`image/ds`):**
   - Dùng `python -m src.cli review-ui` kiểm duyệt tối thiểu `339/339` ảnh `image/ds` (và ~200 ảnh mẫu `archive` ngày/đêm) thành `label_source = 'manual_verified'`.
   - Chạy `split-export --split-version v2_gold` để khóa tập `external_test` đạt chuẩn khoa học.
2. **Thu thập bộ Video kiểm thử đa kịch bản (`data/videos/`):**
   - Chuẩn bị 10–15 đoạn video camera giao thông thực tế (mỗi đoạn 1–3 phút, giữ nguyên read-only) bao phủ 5 kịch bản: (1) Thông thoáng, (2) Đông nhưng chạy nhanh, (3) Dừng đèn đỏ ngắn hạn, (4) Kẹt xe ban ngày, (5) Kẹt xe ban đêm/mưa.
   - Gán nhãn ground truth theo đoạn thời gian (`start_sec`, `end_sec`, `congestion_level` ∈ `{0, 1, 2}`) vào file CSV/MySQL để chấm điểm khách quan.
3. **Mở rộng Schema MySQL (`sql/schema_v2.sql` — backward-compatible):**
   - Bảng `camera_rois`: `(roi_id, camera_id, roi_name, polygon_json, calibration_json, is_active, created_at)`.
   - Bảng `inference_jobs`: `(job_id, input_type ENUM('image','video'), source_path, camera_id, model_version, status, summary_json, output_media_path, created_at)`.
   - Bảng `video_congestion_events`: `(event_id, job_id, start_sec, end_sec, congestion_level, avg_pcu, avg_occupancy, avg_speed_norm, stopped_ratio)`.

#### Phase 2: Nâng cấp Nhận diện phương tiện (Vehicle Detection) & ROI (Tuần 2)
1. **Export bộ dữ liệu 4 lớp chuẩn sang định dạng YOLO:**
   - Viết module `src/data/export_yolo.py` xuất từ MySQL (`v2_gold`, chỉ lấy ảnh đại diện không trùng `.rf.`) ra cấu trúc `images/{train,val,test}` và `labels/{train,val,test}` với 4 lớp thống nhất (`0: motorbike, 1: car, 2: bus, 3: truck`).
2. **Fine-tune & Benchmark Detector mã nguồn mở:**
   - Fine-tune **`yolo11s.pt`** (trên GPU Colab/Kaggle) trên tập giao thông Việt Nam ngày + đêm; so sánh `mAP@50`, `mAP@50-95`, Recall lớp `motorbike` ban đêm với `yolo11n.pt` COCO gốc và `rtdetr-l`.
   - Export trọng số tốt nhất sang **ONNX / OpenVINO** (`model.export(format="openvino")`) để chạy nhanh trên CPU Windows local.
3. **Xây dựng Module ROI (`src/vision/roi.py`):**
   - Hỗ trợ đọc Polygon ROI chuẩn hóa `[0..1]` từ DB/JSON; lọc chỉ giữ các xe có điểm chân đáy bbox `(x_center, y_bottom)` nằm trong vùng ROI.
   - Tính lại `roi_occupancy` = diện tích hợp các bbox nằm trong ROI chia cho **diện tích ROI** (thay vì toàn ảnh).
   - Tích hợp fallback **Auto Road Mask** bằng `SegFormer-B0` (hoặc default bottom-70% road trapezoid nếu chạy chế độ siêu nhẹ) khi gặp ảnh/video từ camera mới chưa cấu hình ROI.

#### Phase 3: Xây dựng Pipeline Xử lý Video & Tracking (Tuần 3–4)
1. **Tích hợp Detector + Tracker (`src/video/tracker.py`):**
   - Dùng `ultralytics` + `ByteTrack` (hỗ trợ chuyển sang `BoT-SORT` qua config) đọc video với `target_fps` cấu hình được (mặc định `5 FPS` trên CPU để tối ưu tốc độ mà vẫn đảm bảo tracking mượt).
2. **Trích xuất đặc trưng động học (`src/video/metrics.py`):**
   - Với mỗi `track_id` trong ROI: tính vector dịch chuyển giữa các frame, chuẩn hóa theo kích thước bbox hoặc qua `supervision.ViewTransformer` (nếu camera có cấu hình 4 điểm hiệu chuẩn phối cảnh).
   - Tính theo từng giây (per-second aggregation):
     - `vehicle_counts` theo 4 lớp & `pcu_score`
     - `roi_occupancy` (%)
     - `norm_mean_speed` & `p25_speed`
     - `stopped_ratio`: tỷ lệ xe có vận tốc nhỏ hơn ngưỡng `v_stop` trong cửa sổ gần nhất
     - `avg_dwell_time`: thời gian trung bình 1 xe lưu lại trong ROI
     - `flow_rate`: số xe đi qua vạch ảo (`LineZone`) mỗi phút
3. **Bộ lọc thời gian & Chống nhầm đèn đỏ (`src/video/temporal.py`):**
   - Áp dụng Sliding Window (mặc định `W = 15s`) và cơ chế **Hysteresis**: chỉ nâng trạng thái lên `Kẹt xe (Level 2)` khi thỏa điều kiện mật độ cao + vận tốc thấp liên tục $\ge T_{\text{confirm}}$ giây (VD: 30–45s), và chỉ hạ trạng thái khi thông thoáng liên tục $\ge T_{\text{clear}}$ giây.

#### Phase 4: Xây dựng Hybrid Congestion Engine cho Ảnh & Video (Tuần 4–5)
1. **Nhánh Ảnh tĩnh (Image Congestion Engine — `src/models/hybrid_image.py`):**
   - Huấn luyện **`LightGBM`** (3 lớp `congestion_level` và nhị phân `congestion_binary`) trên bộ đặc trưng trích xuất từ `yolo11s_vn_traffic` + ROI trên toàn bộ tập `v2_gold`.
   - Huấn luyện bổ sung **`ConvNeXt-Tiny`** (hoặc `EfficientNet-B2`) với kích thước ảnh `384×384` (thay cho `224×224` cũ) và so sánh trực tiếp trên cùng tập `test` & `external_test`.
   - Kết hợp Ensemble có trọng số (Soft Voting) giữa `LightGBM` (đặc trưng đối tượng) và `ConvNeXt` (ngữ cảnh toàn ảnh) -> đạt độ chính xác cao và vẫn xuất được lời giải thích chi tiết.
2. **Nhánh Video (Video Congestion Engine — `src/video/congestion.py`):**
   - Kết hợp quy tắc giao thông chuẩn LoS (mật độ ROI + tốc độ + `stopped_ratio`) với bộ phân loại `LightGBM` theo cửa sổ thời gian.
3. **Mở rộng CLI thống nhất (`src/cli.py`):**
   - `python -m src.cli predict-image --input <img_or_dir> [--roi <json>] [--save-vis outputs/vis/]`
   - `python -m src.cli predict-video --input <video.mp4> [--roi <json>] [--fps 5] [--save-vis outputs/vis/out.mp4]`
   - `python -m src.cli evaluate-video --manifest data/videos/gt.csv`

#### Phase 5: Xây dựng Web App & REST API trực quan (Tuần 5–6)
1. **Backend API (`FastAPI` + Background Worker):**
   - `POST /api/analyze/image`: Upload ảnh (+ tùy chọn polygon ROI) → trả JSON chi tiết + link ảnh đã vẽ bbox/HUD.
   - `POST /api/analyze/video`: Upload video → chạy nền (tránh timeout), cung cấp `GET /api/jobs/{job_id}` để theo dõi tiến độ `%`, sau khi xong trả video đã render, dữ liệu timeline JSON và danh sách sự kiện kẹt xe.
   - `GET/POST /api/cameras/{id}/roi`: Quản lý đa giác ROI theo camera.
2. **Frontend Web UI (nâng cấp từ UI hiện có hoặc tách tab trong Dashboard):**
   - **Tab 1 — Phân tích Ảnh:** Kéo thả ảnh, tùy chọn vẽ nhanh vùng ROI bằng chuột, xem ảnh kết quả kèm bảng thống kê (số xe máy/ô tô/buýt/tải, PCU, % độ phủ, mức độ kẹt xe & độ tin cậy).
   - **Tab 2 — Phân tích Video:** Upload video, xem video kết quả có overlay, biểu đồ đường theo thời gian (Mật độ vs Vận tốc vs Trạng thái kẹt xe), bấm vào từng sự kiện kẹt xe để tua đúng giây tương ứng.
   - **Tab 3 — Lịch sử & Review dữ liệu:** Tích hợp lại công cụ `review-ui` hiện tại vào cùng một hệ thống.

#### Phase 6: Kiểm thử, Đánh giá khoa học & Tối ưu hiệu năng (Tuần 6–7)
1. **Đánh giá định lượng (Benchmark):**
   - **Detection:** `mAP@50`, `Recall` (tách riêng ngày/đêm, riêng lớp `motorbike`).
   - **Image Congestion:** `Accuracy`, `Macro-F1` (3 lớp), `Recall`, `Specificity`, `ROC-AUC` trên `test` và `external_test` (Gold Set `image/ds`), so sánh bảng đối chứng: `MobileNetV3 (cũ)` vs `ConvNeXt-384` vs `YOLO11s + LightGBM` vs `Hybrid Ensemble`.
   - **Video Congestion:** `Event-level F1`, `Frame-level Macro-F1`, tỷ lệ báo động giả trên kịch bản dừng đèn đỏ (`False Alarm Rate`).
2. **Đánh giá hiệu năng hệ thống trên CPU local:**
   - Đo thời gian xử lý 1 ảnh (mục tiêu `< 300ms` trên CPU với OpenVINO/ONNX) và tốc độ xử lý video (mục tiêu đạt `≥ 5 FPS` thực tế với `yolo11s` OpenVINO).
3. **Kiểm thử tự động & Bàn giao:**
   - Bổ sung unit tests & integration tests trong `tests/` cho ROI, video tracker, temporal hysteresis, API upload.
   - Tổng hợp báo cáo khoa học & sơ đồ kết quả cho đồ án thạc sĩ.

---

## 6. Cấu trúc thư mục mở rộng dự kiến

```text
d:\Master\ITS\
├── configs/
│   ├── default.yaml              # Cấu hình chung (quality, labeling, split)
│   └── inference.yaml            # [MỚI] Cấu hình Detector, Tracker, ROI, ngưỡng Video/Hysteresis
├── sql/
│   ├── schema.sql                # Schema gốc (7 bảng)
│   └── schema_v2.sql             # [MỚI] Bảng camera_rois, inference_jobs, video_congestion_events
├── src/
│   ├── data/
│   │   └── export_yolo.py        # [MỚI] Export dữ liệu MySQL -> YOLO format để fine-tune
│   ├── vision/                   # [MỚI] Tầng thị giác dùng chung cho Ảnh & Video
│   │   ├── detector.py           # Wrapper YOLO11 / RT-DETR (PyTorch / ONNX / OpenVINO) + SAHI
│   │   ├── roi.py                # Polygon ROI, lọc xe trong lòng đường, Auto Road Mask (SegFormer)
│   │   └── visualizer.py         # Vẽ bbox, track ID, ROI polygon, HUD overlay (Supervision)
│   ├── video/                    # [MỚI] Pipeline chuyên biệt cho Video
│   │   ├── tracker.py            # ByteTrack / BoT-SORT integration
│   │   ├── metrics.py            # Vận tốc chuẩn hóa, stopped_ratio, dwell_time, flow_rate
│   │   ├── temporal.py           # Sliding window + Hysteresis chống nhiễu đèn đỏ
│   │   └── pipeline.py           # End-to-end video analyzer & video writer
│   ├── models/
│   │   ├── hybrid_image.py       # [MỚI] Trích xuất đặc trưng + LightGBM + Ensemble ConvNeXt
│   │   └── ...                   # (Giữ nguyên cnn.py, train.py, evaluate.py, metrics.py)
│   └── app/                      # [MỚI] Web UI & REST API (FastAPI) cho suy luận Ảnh/Video
│       ├── api.py
│       └── static/
└── data/
    └── videos/                   # [MỚI] Video kiểm thử thực tế (READ-ONLY) + ground truth CSV
```

---

## 7. Tiêu chí nghiệm thu (KPI / Acceptance Criteria) & Quản trị rủi ro

### 7.1. Tiêu chí nghiệm thu mục tiêu
| Hạng mục | Chỉ số đo | Mục tiêu tối thiểu |
| :--- | :--- | :--- |
| **Nhận diện xe (Detector)** | `mAP@50` (4 lớp, tập test ngày + đêm) | $\ge 0.80$ (và `motorbike` ban đêm $\ge 0.70$) |
| **Kẹt xe qua Ảnh (Gold Set `image/ds`)** | `Macro-F1` (3 mức) / `ROC-AUC` (nhị phân) | `Macro-F1 >= 0.78`, `ROC-AUC >= 0.85` (vượt xa mức `0.55` cũ) |
| **Kẹt xe qua Video (10–15 video test)** | `Event-level F1` & `False Alarm` đèn đỏ | `F1 >= 0.80`, không báo nhầm kẹt xe ở các pha dừng đèn đỏ $< 40\text{s}$ |
| **Hiệu năng CPU Local** | Tốc độ suy luận (OpenVINO/ONNX) | Ảnh `< 0.5s/ảnh`; Video xử lý $\ge 5\text{ FPS}$ (chế độ sampling) |

### 7.2. Rủi ro kỹ thuật & Phương án giảm thiểu
1. **Rủi ro CPU local quá chậm khi train & chạy video:**
   - *Giải pháp:* Tách rõ môi trường — fine-tune `yolo11s` và `ConvNeXt` trên Google Colab/Kaggle GPU (chỉ mất 1–2 giờ), sau đó xuất **OpenVINO / ONNX INT8/FP16** để chạy suy luận mượt trên CPU Intel local; xử lý video theo `target_fps = 5`.
2. **Rủi ro nhầm lẫn dừng đèn đỏ thành kẹt xe:**
   - *Giải pháp:* Kết hợp `stopped_ratio` với ngưỡng thời gian duy trì tối thiểu `T_confirm` (30–45s) và kiểm tra xu hướng giải phóng dòng xe (`flow_rate`) sau chu kỳ đèn.
3. **Rủi ro chênh lệch góc camera mới (Domain Shift):**
   - *Giải pháp:* Chuẩn hóa toàn bộ chỉ số theo diện tích **ROI lòng đường** và kích thước trung bình bbox tại vùng đó thay vì dùng ngưỡng pixel cố định.
