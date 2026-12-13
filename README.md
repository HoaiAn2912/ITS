# ITS — Hệ Thống Nhận Biết Kẹt Xe Qua Ảnh & Video

Hệ thống hoàn chỉnh cho bài toán **khai thác dữ liệu phương tiện và nhận biết ùn tắc giao thông qua Ảnh tĩnh & Video** (hỗ trợ cả **CCTV góc chéo** và **Drone góc cao 90°**), sử dụng **`YOLO11s` (4 lớp giao thông Việt Nam, tối ưu ONNX CPU)**, **`Hybrid Tabular MLP` (3 mức độ)**, **`ByteTrack / BoT-SORT` + `Hysteresis` lọc nhiễu đèn đỏ**, **CSDL MySQL 13 bảng (`its_db`)** và **Web App 5 Tab trực quan**.

---

## 1. Yêu cầu môi trường
- **Hệ điều hành:** Windows 10/11 (PowerShell) hoặc Linux/macOS.
- **Python:** Phiên bản `3.10+` (đã kiểm thử ổn định trên Python `3.14`).
- **Cơ sở dữ liệu:** MySQL `8.0+` (trên Windows đảm bảo dịch vụ `MySQL80` đang ở trạng thái `Running`).
- **Phần cứng:** Chạy tốt trên **CPU thường** (RAM tối thiểu `4 GB`, không bắt buộc có GPU NVIDIA khi chạy demo và train `Hybrid MLP`).

---

## 2. Hướng dẫn Cài đặt chi tiết (5 bước)

### Bước 1: Mở thư mục dự án & (Khuyên dùng) tạo môi trường ảo `venv`
Mở **PowerShell** tại thư mục gốc dự án (`d:\Master\ITS`):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Nếu dùng Linux/macOS: `source .venv/bin/activate`. Có thể bỏ qua bước này nếu cài thẳng vào Python hệ thống).*

### Bước 2: Cài đặt các thư viện phụ thuộc
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 3: Cấu hình kết nối MySQL (`.env`) & Khởi tạo 13 bảng CSDL
1. Sao chép file mẫu `.env.example` thành `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Mở file `.env` và điền thông tin MySQL trên máy của bạn:
   ```ini
   DB_HOST=127.0.0.1
   DB_PORT=3306
   DB_USER=root
   DB_PASSWORD=mat_khau_mysql_cua_ban
   DB_NAME=its_db
   ```
3. **Khởi tạo CSDL:**
   - **Cách A (Khởi tạo mới 13 bảng chuẩn hóa — an toàn khi chạy lại nhiều lần):**
     ```powershell
     python -m src.cli init-db
     ```
   - **Cách B (Nếu bạn nhận được file backup `its_db.sql` từ trưởng nhóm):**
     ```powershell
     python -m src.cli init-db
     mysql -u root -p its_db < its_db.sql
     ```

### Bước 4: Kiểm tra vị trí các file Model Weights
Đảm bảo các file trọng số đã được đặt đúng đường dẫn sau:
- `outputs/weights/yolo11s_vn_traffic.onnx` *(Detector chính 4 lớp giao thông VN, tối ưu CPU)*
- `outputs/checkpoints/v1_full/hybrid_mlp/default/best_hybrid.pt` *(Bộ phân loại kẹt xe 3 mức)*

### Bước 5: Chạy bộ kiểm thử tự động để xác nhận cài đặt thành công
```powershell
python -m unittest discover -s tests -v
```
Kết quả mong đợi: **`Ran 46 tests ... OK`**.

---

## 3. Khởi chạy Ứng dụng Web

### 3.1. Web App Chính (5 Tab — Cổng `8780`)
```powershell
python -m src.cli app-ui --port 8780 --weights outputs/weights/yolo11s_vn_traffic.onnx
```
Mở trình duyệt tại **`http://127.0.0.1:8780`**:
- **Tab 1 — Phân tích Ảnh:** Upload ảnh `.jpg/.png`, chọn preset `CCTV` / `Drone`, click chuột vẽ đa giác vùng lòng đường **ROI**, lưu/nạp ROI theo Camera MySQL → xem ảnh kết quả + PCU + `% độ phủ` + phân loại 3 mức (`FREE FLOW` / `MODERATE` / `CONGESTED`).
- **Tab 2 — Phân tích Video:** Upload video `.mp4`, theo dõi tiến độ `%`, xem video có overlay (`#Track_ID`, quỹ đạo, vạch đếm lưu lượng, HUD), biểu đồ diễn biến theo thời gian và bấm vào từng sự kiện kẹt xe để tua đúng giây.
- **Tab 3 — Lịch sử MySQL:** Xem lại toàn bộ lịch sử phân tích Ảnh & Video đã lưu trong `its_db`.
- **Tab 4 — Report Data:** Xem số liệu trực tiếp từ MySQL, 4 biểu đồ phân tích, bảng `model_experiments`, nút làm mới biểu đồ và tải trực tiếp báo cáo Word `.docx`.
- **Tab 5 — Train lại (`%`):** Huấn luyện lại `Hybrid MLP` ngay trên CPU (~25 giây) kèm thanh `%` tiến độ và log từng epoch trực tiếp.

### 3.2. Web UI Kiểm duyệt Dữ liệu & Sửa BBox (`review-ui` — Cổng `8765`)
```powershell
python -m src.cli review-ui --port 8765
```
Mở trình duyệt tại **`http://127.0.0.1:8765`** để kiểm duyệt ảnh, vẽ/sửa khung xe và chốt nhãn Gold Set `manual_verified`.

---

## 4. Các lệnh CLI thường dùng

```powershell
# 1. Phân tích kẹt xe từ 1 ảnh hoặc thư mục ảnh (kèm ảnh trực quan & lưu MySQL)
python -m src.cli predict-image --input data/image/ds/000032.png --preset cctv --save-vis outputs/vis_img.jpg --save-db

# 2. Phân tích kẹt xe từ Video CCTV (ByteTrack + lọc đèn đỏ Hysteresis)
python -m src.cli predict-video --input data/videos/test/highway_mini.mp4 --preset cctv --fps 5 --confirm-sec 10 --save-vis outputs/vis_video.mp4 --save-db

# 3. Phân tích Video Drone góc cao 90° (BoT-SORT bù chuyển động camera CMC)
python -m src.cli predict-video --input data/videos/50m_90d_morning_congkhuA_22_3_15.mp4 --preset drone --fps 3 --max-seconds 10 --save-vis outputs/vis_drone.mp4

# 4. Đánh giá Video theo file ground truth CSV
python -m src.cli evaluate-video --manifest data/videos/gt.csv --fps 3 --confirm-sec 5

# 5. Train lại Hybrid MLP 3 mức trên CPU local (~25 giây, không cần Colab)
python -m src.cli train-hybrid --split-version v1_full --epochs 25 --run-name run_moi

# 6. Nạp thêm dữ liệu ảnh / video mới vào MySQL
python -m src.cli ingest
python -m src.cli ingest-videos
python -m src.cli compute-labels --rule-version v1_pcu_area
python -m src.cli split-export --split-version v2_gold --strategy group_frame

# 7. Tái lập toàn bộ số liệu, 4 biểu đồ và xuất lại báo cáo Word (.docx)
python scripts/generate_report_assets.py
python scripts/export_report_docx.py
```

---

## 5. Xử lý nhanh các lỗi thường gặp (Troubleshooting)

| Lỗi gặp phải | Nguyên nhân & Cách khắc phục |
| :--- | :--- |
| `Can't connect to MySQL server on '127.0.0.1'` | Dịch vụ `MySQL80` chưa chạy → mở Windows **Services** (`services.msc`) tìm `MySQL80` và bấm **Start**, kiểm tra lại `DB_PASSWORD` trong `.env`. |
| `Address already in use` (cổng `8780`) | Cổng `8780` đang có tiến trình dùng → đổi sang cổng khác, VD: `python -m src.cli app-ui --port 8781`. |
| `ModuleNotFoundError: No module named 'lap'` hoặc `'onnxruntime'` | Chạy lại `pip install -r requirements.txt` trong đúng môi trường Python đang dùng. |
| `checkpoint already exists` khi train lại | Hệ thống chặn ghi đè thực nghiệm cũ để bảo toàn lịch sử khoa học → đổi `--run-name` mới (VD: `--run-name run_02`). |

---

## 6. Tài liệu & Báo cáo đi kèm (`docs/report/`)
- **Báo cáo tổng hợp 2 học phần (Khai thác dữ liệu + AI nâng cao):**
  - `docs/report/BAO_CAO_TONG_HOP_ITS.docx` (bản Word sẵn sàng nộp, chèn đủ 4 biểu đồ)
  - `docs/report/BAO_CAO_TONG_HOP_ITS.md` (bản Markdown)
- **Cẩm nang bảo vệ hội đồng cho nhóm 6 thành viên (kịch bản phân vai, demo 3 phút & 15 câu phản biện):**
  - `docs/report/TAI_LIEU_BAO_VE_HOI_DONG_6_THANH_VIEN.docx`
  - `docs/report/TAI_LIEU_BAO_VE_HOI_DONG_6_THANH_VIEN.md`
