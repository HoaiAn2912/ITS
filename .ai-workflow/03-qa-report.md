# BÁO CÁO KIỂM THỬ & NGHIỆM THU (QA REPORT)
**Ngày kiểm thử:** 28/11/2026  
**Người kiểm thử:** Antigravity (QA Automation Tester)  
**Đối tượng kiểm thử:** Mã nguồn triển khai bởi Codex theo `.ai-workflow/01-plan-and-spec.md` (v1.1) & `.ai-workflow/02-codex-review.md`  
**Môi trường:** Windows local, Python `3.14.6`, PyTorch `2.15.0+cpu`, MySQL `MySQL80` (`its_db`)

---

## 1. TRẠNG THÁI TỔNG QUAN
- **Kết luận:** **`PASSED`** (10/10 Acceptance Criteria đạt, kèm các kiểm thử âm tính & mở rộng `group_camera`).
- **Số Bug nghiêm trọng (Blocker/Major):** `0`.
- **Số điểm cải tiến nhỏ (Non-blocking / Recommendations):** `2` (ghi nhận tại Mục 3 để cân nhắc ở vòng nâng cấp tiếp theo).

---

## 2. CHI TIẾT TỪNG TEST CASE (AC-01 → AC-10)

| Mã AC | Hạng mục | Kịch bản đã chạy thực tế | Kết quả thực tế vs Kỳ vọng | Kết luận |
| :--- | :--- | :--- | :--- | :---: |
| **AC-01** | **Khởi tạo MySQL (`init-db`)** | Chạy `python -m src.cli init-db` 2 lần liên tiếp + kiểm tra `SHOW TABLES`, `SELECT * FROM vehicle_classes`. | Exit code `0` cả 2 lần (idempotent). Đủ 7 bảng đúng schema trong `its_db`; `vehicle_classes` có đủ 4 lớp `(0: motorbike=0.25, 1: car=1.0, 2: bus=2.0, 3: truck=2.5)`. | **PASS** |
| **AC-02** | **Nạp dữ liệu & Chuẩn hóa lớp (`ingest`)** | Chạy lại `python -m src.cli ingest --limit-per-source 50` + kiểm tra SQL bảng `images` và `vehicle_annotations`. | Exit code `0`. Tổng `images = 49,609` (15,396 daytime valid; 33,687 nighttime valid; 16 blurry; 171 duplicate; 339 ds valid) — không tăng bản ghi trùng khi chạy lại. `vehicle_annotations` có `366,906` bbox `yolo_archive`, **0** dòng có `class_id` ngoài `{0,1,2,3}` hay `width/height <= 0`. Dữ liệu gốc `data/archive`, `data/image/ds` giữ nguyên. | **PASS** |
| **AC-03** | **Auto-prelabel `image/ds`** | Chạy lại `python -m src.cli autolabel-ds --limit 5` + kiểm tra SQL `image_ds` và `source='yolo_auto'`. | Exit code `0`, trả về `0` (idempotent vì `339/339` ảnh DS đã có `autolabel_done = 1`). Có `3,556` bbox `yolo_auto` hợp lệ trong `{0,1,2,3}` (860 moto, 1,689 car, 374 bus, 633 truck). | **PASS** |
| **AC-04** | **Gán nhãn proxy Tầng 2 (`compute-labels`)** | Truy vấn kiểm tra `congestion_labels` cho `rule_version='v1_pcu_area'`. | Tổng `49,422` nhãn cho ảnh hợp lệ. `pcu_score` ∈ `[0.0, 48.25]`, `bbox_area_ratio` ∈ `[0.0, 0.6326]`. `congestion_binary`: `0 = 41,188`, `1 = 8,234`. `congestion_level`: `0 = 17,106`, `1 = 24,082`, `2 = 8,234`. Đủ cả 2 lớp nhị phân và 3 mức độ. | **PASS** |
| **AC-05** | **Kiểm duyệt thủ công (`export/import-review`)** | Chạy trên phiên bản cô lập `v1_qa_ac05`: `export_review` (20 dòng) → sửa 5 dòng (`review_confirmed=1`, đảo nhãn hợp lệ) → `import_review` → test âm tính (`binary=1, level=0`) → chạy lại `compute_labels('v1_qa_ac05')` → dọn sạch `v1_qa_ac05`. | `import_review` cập nhật đúng 5 dòng thành `label_source='manual_verified'`, `verified_by='qa_antigravity'`. Case âm tính bị chặn đúng bằng `ValueError`. Sau khi chạy lại `compute_labels`, **5/5 dòng thủ công được giữ nguyên 100%**, không bị ghi đè. | **PASS** |
| **AC-06** | **Chia tập chống Data Leakage (`split-export`)** | Kiểm tra SQL trên `v1_full` (`group_frame`), test chống ghi đè `split_export('v1_full', ...)`, và test chiến lược `group_camera` trên `v1_qa_cam` (rồi dọn sạch). | `v1_full`: `train=22,647`, `val=4,854`, `test=4,851`; **0** frame gốc trùng split, **0** SHA-256 hash trùng split, **0** ảnh `image_ds` trong `train`. Chạy lại `v1_full` bị chặn đúng (`ValueError`). `group_camera` chia `22,677/4,900/4,775` với **0** camera trùng xuyên split. | **PASS** |
| **AC-07** | **Huấn luyện CNN trên CPU local (`train`)** | Chạy `python -m src.cli train --split-version v1_test --backbone mobilenet_v3_small --epochs 1 --batch-size 16 --max-train-samples 32 --freeze-backbone --run-name qa_smoke_ac07`. | Exit code `0`. Chạy ổn định trên CPU (`epoch=1 loss=0.7361 val_f1=0.4400`), sinh checkpoint riêng biệt tại `outputs/checkpoints/v1_test/mobilenet_v3_small/qa_smoke_ac07/best_model.pt`. | **PASS** |
| **AC-08** | **Đánh giá & Ghi log thực nghiệm (`evaluate`)** | Chạy `python -m src.cli evaluate --checkpoint outputs/checkpoints/v1_test/mobilenet_v3_small/qa_smoke_ac07/best_model.pt --split-version v1_test` + kiểm tra bảng `model_experiments`. | Exit code `0`. Xuất đủ `accuracy`, `recall_sensitivity`, `specificity`, `precision_score`, `f1_score`, `roc_auc`, `confusion_matrix`, breakdown `daytime`/`nighttime`, ghi chú `limitation` rõ ràng và lưu thành công bản ghi `experiment_id = 3` vào MySQL. | **PASS** |
| **AC-09** | **Suy luận ảnh mới (`predict`)** | Chạy `python -m src.cli predict --checkpoint outputs/checkpoints/v1_test/mobilenet_v3_small/qa_smoke_ac07/best_model.pt --image data/image/ds/000032.png`. | Exit code `0`. Trả JSON hợp lệ: `probability = 0.5745` (trong `[0, 1]`), `label = "congested"`. | **PASS** |
| **AC-10** | **Kiểm thử đơn vị (`compileall` & `unittest`)** | Chạy `python -m compileall -q src tests` và `python -m unittest discover -s tests -v`. | Exit code `0`. `3/3` unit tests đạt (`test_metrics_and_zero_denominator`, `test_night_classes_and_invalid_boxes`, `test_union_area_does_not_double_count`). | **PASS** |

---

## 3. GHI NHẬN CẢI TIẾN NHỎ (NON-BLOCKING — TÙY CHỌN CHO VÒNG SAU)

Không có lỗi chặn nghiệm thu, tuy nhiên trong quá trình đọc code và kiểm thử có 2 điểm nhỏ nên cân nhắc nếu triển khai giai đoạn nâng cấp:
1. **Tên file báo cáo trong `src/models/evaluate.py` (dòng 46–49):** Hiện lưu theo mẫu `{split_version}_{eval_split}.json/.md`. Nếu sau này so sánh nhiều mô hình (ví dụ `mobilenet_v3_small` vs `resnet18`) trên cùng `v1_full`, file báo cáo trên đĩa sẽ ghi đè lẫn nhau (dù bảng `model_experiments` trong MySQL vẫn lưu đầy đủ từng dòng). Nên cân nhắc gắn thêm tên `backbone` / `run_name` vào tên file báo cáo.
2. **Trường hợp biên `val_f1 is None` trong `src/models/train.py` (dòng 63–68):** Nếu tập `val` bị chỉ còn 1 lớp dẫn tới `val_f1 = None`, `score = -1.0` không lớn hơn `best = -1.0` nên không lưu file `best_model.pt` nhưng hàm vẫn trả về đường dẫn `checkpoint`. Nên kiểm tra `if not checkpoint.exists()` và báo lỗi rõ nếu có nâng cấp sau này.

---

## 4. KHUYẾN NGHỊ BƯỚC TIẾP THEO CHO NGƯỜI NGHIÊN CỨU
1. Hệ thống kỹ thuật đã **sẵn sàng 100% (`PASSED`)** cho giai đoạn thực nghiệm đồ án.
2. Thực hiện kiểm duyệt thủ công mẫu trong `data/processed/review_sample.csv` (đặc biệt các ảnh `image_ds`, đặt `review_confirmed = 1`), chạy `import-review` rồi `split-export --split-version v2_gold` để kích hoạt `external_test.csv` có Gold Standard ground truth.
3. Chạy huấn luyện đầy đủ trên toàn bộ `22,647` ảnh (ví dụ `--run-name full_mobilenet_01` và `--backbone resnet18 --run-name full_resnet18_01`) thay thế cho checkpoint smoke test 120 ảnh hiện tại.
