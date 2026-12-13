# Kế Hoạch 7 Ngày Hoàn Thiện Sản Phẩm ITS (Mô Hình: Codex Viết 100% Code — Team 6 Người Làm Data, Review & Phản Biện)

**Mô hình vận hành:**
- **Codex** chịu trách nhiệm viết **100% mã nguồn** theo danh sách Task tuần tự `C1 → C12` (tuân thủ [AGENTS.md](file:///d:/Master/ITS/AGENTS.md), **không sửa** `.ai-workflow/01-plan-and-spec.md`).
- **6 thành viên không tự code thủ công**, tập trung vào 3 việc tạo giá trị cao nhất:
  1. **Cung cấp, làm sạch & chỉnh sửa dữ liệu / mẫu thực tế** (ảnh Gold Set, video đa kịch bản, đa giác ROI, bộ mẫu khó).
  2. **Review code & phản biện logic nghiệp vụ** (bắt lỗi edge-case, chống Data Leakage, phát hiện báo nhầm đèn đỏ, đánh giá sai số thực tế).
  3. **Kiểm thử QA, vận hành chạy GPU Colab & hoàn thiện báo cáo/demo**.

---

## 1. Phân vai 6 thành viên (Human-in-the-loop) & Luồng phối hợp với Codex

```mermaid
flowchart LR
    L["TV1: Leader (Bạn)<br/>Chốt Spec & Giao Task C1..C12"] --> CX["CODEX<br/>Viết 100% code + Unit Test"]
    DATA["TV2, TV3, TV4<br/>Cung cấp & Chỉnh sửa Data,<br/>Ảnh Gold Set, Video GT, ROI, GPU"] --> CX
    CX --> REV["TV5 & TV6<br/>Review Code, Phản biện Logic,<br/>Test QA trên mẫu thật"]
    REV -->|"Phản biện / Bug list"| L
    REV -->|"PASS"| MERGE["TV1: Merge main<br/>& Cập nhật Release"]
```

| Thành viên | Vai trò chính | Nhiệm vụ cụ thể (KHÔNG viết code) | Đầu ra chịu trách nhiệm |
| :--- | :--- | :--- | :--- |
| **TV1 — Leader (Bạn)** | Điều phối Codex & Chủ nhiệm sản phẩm | Giao Task `C1..C12` cho Codex; duyệt Spec & kết quả phản biện; kiểm soát tiến độ 7 ngày; merge `main`; thuyết trình chính. | Quyết định Spec, bản Release `v1.0`, tổng hợp bảo vệ |
| **TV2 — Data Lead (Ảnh & Gold Set)** | Chuẩn hóa & chỉnh sửa mẫu Ảnh | Dùng `review-ui` kiểm duyệt/sửa bbox & nhãn cho `339` ảnh `image/ds` + `200` ảnh biên ngày/đêm `archive`; phân loại bộ ảnh lỗi/mờ/khó. | Gold Set `v2_gold` (`manual_verified`), bảng thống kê EDA ảnh |
| **TV3 — Data Lead (Video & Kịch bản)** | Cung cấp & gán nhãn mẫu Video | Thu thập, cắt gọn `12–15` video giao thông thực tế (5 kịch bản: thông thoáng, đông chạy nhanh, dừng đèn đỏ, kẹt ngày, kẹt đêm/mưa); gán nhãn mốc giây trong `data/videos/gt.csv`. | Thư mục `data/videos/` + `gt.csv`, phản biện logic đèn đỏ |
| **TV4 — ROI Samples & GPU Operator** | Hiệu chỉnh mẫu ROI & Chạy train GPU | Cung cấp mẫu đa giác ROI chuẩn cho từng góc camera; gom ảnh/video góc khó; bấm chạy script Colab/Kaggle GPU (do Codex viết) để train `YOLO11s` & `ConvNeXt` rồi tải weights `.pt/.onnx` về cho nhóm. | Bộ `roi_samples.json`, weights `yolo11s_vn.pt/.onnx`, `convnext_384.pt` |
| **TV5 — Code Reviewer & Logic Critic** | Review code & Phản biện thuật toán | Đọc code Codex viết, soi lỗ hổng logic (Data Leakage, ngưỡng PCU/ROI, công thức tốc độ, tính tái lập), phân tích các ảnh/video dự đoán sai (FP/FN) để đề xuất chỉnh sửa Spec. | Báo cáo phản biện từng vòng trong `02-codex-review.md` |
| **TV6 — QA Tester & Demo Lead** | Kiểm thử thực tế & Chuẩn bị Demo | Test trực tiếp Web UI (`app-ui`, `review-ui`) bằng bộ dữ liệu thật của TV2/TV3; bắt lỗi UX/edge-case; ghi báo cáo QA; chuẩn bị slide & video demo backup. | Báo cáo QA `03-qa-report.md`, Slide & Video Demo |

---

## 2. Danh sách 12 Codex Coding Tasks (`C1 → C12`) theo từng ngày

> [!TIP]
> Vì toàn bộ code do **Codex viết tập trung dưới sự điều phối của Leader (TV1)**, dự án loại bỏ hoàn toàn rủi ro xung đột Git giữa 6 người. Mỗi ngày Codex chỉ cần hoàn thành **2 Task rõ ràng**, sau đó TV5/TV6 review & test ngay trên dữ liệu thật của TV2/TV3/TV4.

### NGÀY 1 — Khởi động Dữ liệu + Codex Tasks `C1`, `C2`
**Việc của Team (Data & Review):**
- **TV1:** Khởi tạo repo/nhánh `dev`, chạy `python -m src.cli init-db` xác nhận đủ 10 bảng MySQL, phân công lịch giao mẫu.
- **TV2:** Mở `python -m src.cli review-ui --port 8765`, chỉnh sửa bbox & chốt nhãn `manual_verified` cho **170 ảnh đầu** của `image/ds`.
- **TV3:** Thu thập **12–15 video giao thông thật** (1–3 phút/video, đủ 5 kịch bản) đưa vào `data/videos/`.
- **TV4:** Chọn 5 camera đại diện, chuẩn bị tọa độ mẫu ROI thực tế; chuẩn bị tài khoản Colab/Kaggle GPU.
- **TV5 & TV6:** Chạy thử toàn bộ lệnh hiện có (`unittest`, `predict-image`, `predict-video`, `app-ui`) để lập danh sách điểm cần cải thiện đầu tiên.

**Việc của Codex (TV1 giao):**
- **Task `C1` — Script Train YOLO11s trên GPU & Lưu log Hybrid vào MySQL:**
  - *File đích:* `scripts/colab_train_yolo.py` (mới), [hybrid_image.py](file:///d:/Master/ITS/src/models/hybrid_image.py) (sửa).
  - *Yêu cầu:* Viết script 1-click cho TV4 chạy trên Colab/Kaggle (train `yolo11s.pt` 4 lớp, `imgsz=640`, `epochs=40`, tự xuất `best.pt` + `best.onnx`); đồng thời cập nhật `train-hybrid` tự động ghi kết quả đánh giá vào bảng `model_experiments` trong MySQL + xuất báo cáo `.md`.
  - *Nghiệm thu:* `python -m src.cli train-hybrid --split-version v1_full --epochs 25` ghi thành công 1 dòng vào `model_experiments`; `python -m src.cli export-yolo --split-version v1_full --limit-per-split 50 --output outputs/test_yolo` exit code `0`.
- **Task `C2` — CRUD ROI theo Camera trong MySQL & Bộ test API nền:**
  - *File đích:* [roi.py](file:///d:/Master/ITS/src/vision/roi.py) (sửa), `tests/test_app_api.py` (mới).
  - *Yêu cầu:* Thêm `save_camera_roi()` và `get_active_roi()` thao tác bảng `camera_rois` (parameterized SQL, validate >= 3 điểm `[0..1]`); viết unit test tự động cho [server.py](file:///d:/Master/ITS/src/app/server.py) (upload ảnh, lỗi ROI, chống path traversal `/outputs/..`).
  - *Nghiệm thu:* `python -m unittest discover -s tests -v` pass 100%.

---

### NGÀY 2 — Chốt Gold Set & Video GT + Codex Tasks `C3`, `C4`
**Việc của Team (Data & Review):**
- **TV2:** Hoàn tất kiểm duyệt **339/339 ảnh `image/ds`** → chạy `split-export --split-version v2_gold --strategy group_frame`.
- **TV3:** Hoàn tất file nhãn ground truth `data/videos/gt.csv` (`video_path,start_sec,end_sec,congestion_level,scenario`) cho toàn bộ 12–15 video.
- **TV4:** Chạy `export-yolo --split-version v1_full`, upload lên Colab/Kaggle GPU và bấm chạy `scripts/colab_train_yolo.py` (của `C1`) để huấn luyện `yolo11s_vn_traffic`.
- **TV5:** Review code `C1`, `C2`, kiểm tra bản ghi MySQL `model_experiments` và `camera_rois`; phản biện logic chuẩn hóa đặc trưng trong `hybrid_image.py`.
- **TV6:** Kiểm tra bộ test `tests/test_app_api.py` và thử upload 10 ảnh biên (ảnh mờ, ban đêm, không có xe) lên `app-ui`.

**Việc của Codex (TV1 giao):**
- **Task `C3` — Vạch đếm lưu lượng (`VirtualLineCounter`) & Hỗ trợ RTSP trong Video Pipeline:**
  - *File đích:* `src/video/line_counter.py` (mới), [pipeline.py](file:///d:/Master/ITS/src/video/pipeline.py), [visualizer.py](file:///d:/Master/ITS/src/vision/visualizer.py).
  - *Yêu cầu:* Đếm xe đi qua vạch ngang mặc định `y = 0.65` (không đếm trùng cùng `track_id`) → tính `flow_rate_per_min` và `pcu_flow_per_min`, hiển thị lên HUD video; hỗ trợ input `rtsp://` với ràng buộc `max_seconds` an toàn.
  - *Nghiệm thu:* Unit test cắt vạch pass + `predict-video` trả trường `avg_flow_per_min`.
- **Task `C4` — Nâng cấp CNN lên `384×384` + Hỗ trợ `convnext_tiny`:**
  - *File đích:* [cnn.py](file:///d:/Master/ITS/src/models/cnn.py), [dataset.py](file:///d:/Master/ITS/src/models/dataset.py), [train.py](file:///d:/Master/ITS/src/models/train.py), [evaluate.py](file:///d:/Master/ITS/src/models/evaluate.py), [cli.py](file:///d:/Master/ITS/src/cli.py).
  - *Yêu cầu:* Bổ sung tham số `--img-size` (mặc định `224`, hỗ trợ `384`) và backbone `convnext_tiny`; lưu `img_size` vào checkpoint `.pt` để `evaluate`/`predict` đọc đúng tự động.
  - *Nghiệm thu:* Smoke train `--backbone convnext_tiny --img-size 384 --epochs 1 --max-train-samples 32 --freeze-backbone` chạy thành công không lỗi.

---

### NGÀY 3 — Đánh giá trên Dữ liệu thật + Codex Tasks `C5`, `C6`
**Việc của Team (Data & Review):**
- **TV4:** Tải weights `yolo11s_vn_traffic.pt` và `yolo11s_vn_traffic.onnx` từ Colab về `outputs/weights/`; bắt đầu chạy train `convnext_tiny` (`--img-size 384`) trên `v2_gold` tại Colab GPU.
- **TV2 & TV3:** Phối hợp TV5 kiểm tra các mẫu ảnh `v2_gold` và video `gt.csv` có nhãn giáp ranh (borderline giữa `Moderate` và `Congested`) để thống nhất tiêu chí đánh giá.
- **TV5:** Review code `C3`, `C4`; phản biện cách tính `flow_rate_per_min` khi camera góc chéo và đề xuất điều chỉnh nếu cần.
- **TV6:** Kiểm tra video overlay xuất ra từ `C3` (chữ HUD có bị che khuất không, màu sắc rõ ràng trên nền sáng/tối không).

**Việc của Codex (TV1 giao):**
- **Task `C5` — Hỗ trợ ONNX CPU trong Detector & Script Benchmark Detector:**
  - *File đích:* [detector.py](file:///d:/Master/ITS/src/vision/detector.py), `scripts/benchmark_detector.py` (mới).
  - *Yêu cầu:* Nạp trực tiếp `.onnx` (qua `onnxruntime`) trong `VehicleDetector`, tự nhận diện 4 lớp ITS; viết script benchmark so sánh `yolo11n.pt` (COCO) vs `yolo11s_vn_traffic.pt` vs `yolo11s_vn_traffic.onnx` về số xe phát hiện, `Recall` ban đêm và thời gian chạy `ms/ảnh` trên CPU local.
  - *Nghiệm thu:* `python scripts/benchmark_detector.py` chạy thành công và xuất `outputs/reports/detector_benchmark.md`.
- **Task `C6` — Công cụ Đánh giá Video (`evaluate-video`) & Đánh giá End-to-End Hybrid Ảnh (`v2_gold`):**
  - *File đích:* `src/video/evaluate_video.py` (mới), [hybrid_image.py](file:///d:/Master/ITS/src/models/hybrid_image.py), [cli.py](file:///d:/Master/ITS/src/cli.py).
  - *Yêu cầu:*
    1. Lệnh `evaluate-video --manifest data/videos/gt.csv` chấm `Frame-level Macro-F1`, `Event-level F1` và `Red-light False Alarm Rate`, xuất `outputs/reports/video_eval.md`.
    2. Bổ sung **Soft-Voting Ensemble** (`Hybrid MLP` + `CNN checkpoint`) trong `analyze_image` và lệnh `evaluate-hybrid --split-version v2_gold --eval-split external_test` chạy Detector thật trên ảnh `image/ds` so với ground truth `manual_verified`.
  - *Nghiệm thu:* Chạy thông cả `evaluate-video` và `evaluate-hybrid`, xuất đầy đủ báo cáo JSON/Markdown.

---

### NGÀY 4 — Nâng cấp Web UI Trực Quan + Codex Tasks `C7`, `C8`
**Việc của Team (Data & Review):**
- **TV4:** Tải `convnext_384.pt` từ Colab về, chạy lại `benchmark_detector.py` và gửi số liệu cho TV5.
- **TV5:** Chạy `evaluate-video` và `evaluate-hybrid` trên dữ liệu thật của TV2/TV3; **mổ xẻ top 15 ảnh & video dự đoán sai** (ghi rõ nguyên nhân: sai do bbox, sai do ROI hay sai do ngưỡng Hysteresis) để giao Codex sửa ở Ngày 5.
- **TV2 & TV3:** Kiểm tra lại các mẫu bị báo sai trong danh sách của TV5 (xác nhận lại nhãn người gán có bị nhầm không, chỉnh sửa lại mẫu nếu cần).
- **TV6:** Lập kịch bản test giao diện (Test Case UI) cho tính năng vẽ ROI bằng chuột và xem lịch sử MySQL.

**Việc của Codex (TV1 giao):**
- **Task `C7` — Interactive Canvas Vẽ ROI bằng chuột trên Web UI (Ảnh & Video):**
  - *File đích:* [index.html](file:///d:/Master/ITS/src/app/static/index.html) (có thể tách `src/app/static/app.js`, `style.css`).
  - *Yêu cầu:* Cho phép người dùng click chuột chấm các đỉnh đa giác ROI trực tiếp trên ảnh tải lên hoặc trên frame đầu tiên của video (tự trích frame bằng `<canvas>` trên trình duyệt), có nút **Hoàn tất / Xóa / Dùng ROI mặc định**, tự chuyển về tọa độ `[0..1]` gửi API.
  - *Nghiệm thu:* TV6 thao tác chấm ROI bằng chuột trên cả ảnh và video, khung ROI trên kết quả khớp chính xác vùng đã vẽ.
- **Task `C8` — Tích hợp Lịch sử MySQL, Quản lý Camera ROI & Tua Video theo Sự kiện:**
  - *File đích:* [server.py](file:///d:/Master/ITS/src/app/server.py), [index.html](file:///d:/Master/ITS/src/app/static/index.html).
  - *Yêu cầu:*
    1. API `GET /api/history`, `GET /api/cameras`, `POST /api/cameras/{id}/roi` đọc/ghi trực tiếp bảng `inference_jobs`, `video_congestion_events`, `camera_rois`.
    2. Tab 3 **Lịch sử phân tích** xem lại các ảnh/video đã chạy từ MySQL; tự động `save_db=True` khi chạy từ UI (có fallback an toàn nếu DB tạm ngắt).
    3. Trên Tab Video: click vào bất kỳ sự kiện kẹt xe nào trong bảng sẽ tua `<video>` đến đúng giây `start_sec`.
  - *Nghiệm thu:* Upload ảnh & video → F5 tải lại trang → Tab 3 vẫn hiển thị đầy đủ; bấm dòng sự kiện tua đúng giây trên video player.

---

### NGÀY 5 — Tinh chỉnh theo Phản biện Thực tế & Code Freeze (`C9`, `C10`)
**Việc của Team (Data & Review):**
- **TV1 + TV5:** Chốt danh sách tinh chỉnh từ báo cáo phân tích lỗi Ngày 4 (ngưỡng PCU/ROI, lọc đèn đỏ, trọng số Ensemble) để giao Codex làm Task `C9`.
- **TV2 & TV3:** Chuẩn bị **Bộ dữ liệu Demo chuẩn** (`data/demo/`: 6 ảnh ngày/đêm đủ 3 mức + 3 video tiêu biểu: thông thoáng, dừng đèn đỏ, kẹt xe).
- **TV6:** Review toàn bộ luồng Web UI sau `C7`, `C8`; ghi nhận tất cả lỗi hiển thị/thao tác.

**Việc của Codex (TV1 giao):**
- **Task `C9` — Tinh chỉnh Ngưỡng Video/Ảnh & Đóng gói Cấu hình mặc định:**
  - *File đích:* [temporal.py](file:///d:/Master/ITS/src/video/temporal.py), [configs/inference.yaml](file:///d:/Master/ITS/configs/inference.yaml), [hybrid_image.py](file:///d:/Master/ITS/src/models/hybrid_image.py).
  - *Yêu cầu:* Áp dụng các điều chỉnh từ báo cáo phản biện Ngày 4 của TV5 (kết hợp `flow_rate_per_min` + `stopped_ratio` + `confirm_congested_sec` để đạt `Red-light False Alarm = 0%`); đặt cấu hình mặc định dùng model tốt nhất (`yolo11s_vn_traffic.onnx` + `best_hybrid.pt`).
  - *Nghiệm thu:* Chạy lại `evaluate-video` (`Event-level F1 >= 0.80`, không báo nhầm đèn đỏ) và `evaluate-hybrid` trên `v2_gold` (`ROC-AUC >= 0.85`).
- **Task `C10` — Bộ Kiểm thử E2E Toàn diện (`test_e2e_pipeline.py`):**
  - *File đích:* `tests/test_e2e_pipeline.py` (mới).
  - *Yêu cầu:* Tự động test toàn bộ vòng đời: `init-db` → `predict-image` (ngày/đêm/không xe/ROI tùy chỉnh) → `predict-video` → Web API (`analyze/image`, `analyze/video`, `history`, `cameras/roi`).
  - *Nghiệm thu:* `python -m unittest discover -s tests -v` pass 100%.
- **18:00 (TV1):** **CODE FREEZE v1.0** — đóng băng tính năng mới.

---

### NGÀY 6 — Tổng Kiểm thử QA, Sửa Bug & Đóng gói Tài liệu (`C11`, `C12`)
**Việc của Team (QA & Phản biện cuối):**
- **TV6 (QA Lead) + TV5 (Reviewer) + TV2/TV3/TV4:** Chạy kiểm thử chéo trên máy Windows CPU local với toàn bộ bộ mẫu khó:
  - Ảnh hỏng/corrupt, tên file tiếng Việt có dấu cách, ảnh cực tối ban đêm, video FPS lẻ/không tiếng, upload file lớn, ROI sai định dạng, tắt bật MySQL.
  - Ghi toàn bộ lỗi phát hiện vào `.ai-workflow/03-qa-report.md` (Vòng v2).
- **TV1:** Phân loại bug (Blocker / Major / Minor) và giao Codex xử lý dứt điểm trong ngày.

**Việc của Codex (TV1 giao):**
- **Task `C11` — Sửa toàn bộ Bug từ QA Report Vòng v2:**
  - *File đích:* Theo danh sách lỗi trong `.ai-workflow/03-qa-report.md`.
  - *Yêu cầu:* Sửa triệt để 100% Blocker & Major bug, bổ sung regression test cho từng lỗi đã sửa, cập nhật báo cáo bàn giao trong `.ai-workflow/02-codex-review.md`.
  - *Nghiệm thu:* Toàn bộ test case trong `03-qa-report.md` chuyển trạng thái **PASS**.
- **Task `C12` — Viết `README.md` & Chuẩn hóa `requirements.txt`:**
  - *File đích:* `README.md` (mới), `requirements.txt` (cập nhật).
  - *Yêu cầu:* Viết hướng dẫn cài đặt Windows + MySQL từ đầu trong 5 phút, danh sách lệnh CLI, hướng dẫn sử dụng Web UI, và bảng tổng hợp kết quả thực nghiệm (so sánh `MobileNetV3` cũ vs `ConvNeXt-384` vs `YOLO11s + Hybrid` vs `Video ByteTrack`).
  - *Nghiệm thu:* TV6 làm theo đúng `README.md` khởi chạy thành công không cần hỏi thêm.
- **18:00 (TV1):** Merge `dev` → `main`, gắn tag **`v1.0`**.

---

### NGÀY 7 — Hoàn thiện Báo cáo Khoa học, Diễn tập & Bảo vệ Sản phẩm
**Cả 6 thành viên (không cần code thêm):**
- **Sáng (08:30 – 12:00):**
  - **TV1 (Leader) & TV5:** Hoàn thiện Slide thuyết trình (Bài toán → Hạn chế CNN cũ → Kiến trúc Lai Ảnh/Video → Mô hình mã nguồn mở → Bảng Benchmark & Phân tích sai số → Demo).
  - **TV2 & TV3:** Hoàn thiện phần Mô tả bộ dữ liệu (49,609 ảnh + 339 Gold Set + 12–15 video thực tế), biểu đồ EDA và ví dụ minh họa các ca khó (đêm, dừng đèn đỏ).
  - **TV4 & TV6:** Quay sẵn **video backup demo 3 phút** (phòng sự cố lúc trình chiếu) và kiểm tra máy demo chạy mượt `http://127.0.0.1:8780` với bộ `data/demo/`.
- **Chiều (14:00 – 17:00):**
  - **Cả 6 thành viên:** Tổng duyệt thuyết trình & hỏi-đáp phản biện chéo (mỗi thành viên đóng vai hội đồng đặt 3 câu hỏi khó về phần của nhóm).
  - **TV1:** Đóng gói bàn giao cuối cùng (tag `v1.0`, file SQL schema, checkpoints, báo cáo benchmark, slide & video demo).

---

## 3. Quy trình 4 bước mỗi khi Leader giao Task cho Codex

1. **Bước 1 — Giao Task (`TV1`):** Gửi Codex đúng 1 Task (`C1..C12`) theo mẫu dưới đây kèm dữ liệu mẫu/phản biện từ nhóm.
2. **Bước 2 — Codex Code & Tự Test:** Codex ghi đánh giá ngắn vào `.ai-workflow/02-codex-review.md`, viết code, chạy lệnh nghiệm thu và bàn giao.
3. **Bước 3 — Team Review & Phản biện (`TV5` + `TV6` + Data Leads):**
   - `TV5` đọc diff code, kiểm tra công thức/logic, chạy thử trên mẫu khó của `TV2`/`TV3`.
   - `TV6` test thực tế trên CLI/UI và ghi nhận bug (nếu có).
4. **Bước 4 — Chốt & Merge (`TV1`):** Nếu PASS → merge vào `dev` và chuyển sang Task kế tiếp; nếu có phản biện/bug → gửi lại Codex sửa ngay trong cùng ngày.

### Mẫu Prompt chuẩn TV1 dùng để giao Task cho Codex
```text
Triển khai Task [C1..C12] theo kế hoạch và quy tắc trong AGENTS.md:
- File được phép tạo/sửa: [LIỆT KÊ FILE ĐÍCH]
- KHÔNG sửa .ai-workflow/01-plan-and-spec.md.
- Yêu cầu kỹ thuật: [DÁN NỘI DUNG TASK]
- Phản biện/Dữ liệu mẫu từ team (nếu có): [GHI CHÚ CỦA TV2/TV3/TV5/TV6]
- Điều kiện bàn giao: Chạy [LỆNH NGHIỆM THU] đạt exit code 0, toàn bộ unit test PASS và cập nhật báo cáo bàn giao vào .ai-workflow/02-codex-review.md.
```
