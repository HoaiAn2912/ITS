# Quy trình dữ liệu và đánh nhãn cho hệ thống ITS

**Phiên bản:** 11/12/2026  
**Phạm vi:** Dự án local `D:\Master\ITS`, ảnh tĩnh, video, nhãn phương tiện và nhãn trạng thái giao thông.  
**Đối tượng sử dụng:** Người chuẩn bị dữ liệu, người đánh nhãn, người huấn luyện mô hình và người kiểm thử.

## 1. Mục đích và giới hạn

Tài liệu này trình bày quy trình từ dữ liệu gốc đến kết quả kiểm định. Hệ thống hiện chạy được trên máy local; nhãn tự sinh `v1_pcu_area` chỉ đo **mật độ biểu kiến của một ảnh**, không chứng minh ùn tắc thực tế hoặc dự báo tương lai. Chỉ báo cáo chất lượng ùn tắc thực địa sau khi ảnh Gold và video có nhãn thời gian được người duyệt độc lập, chia tập không rò rỉ và đánh giá đầu cuối.

Một ảnh Gold cần tách hai quyết định: **khung từng xe** (lớp và tọa độ) và **nhãn cấp ảnh** (mức 0/1/2 do người quan sát xác nhận). Lưu thêm khung xe không tự đổi nhãn cấp ảnh thành `manual_verified`. Video Gold cần gắn mức giao thông cho **toàn bộ trục thời gian** và ghi rõ ca đèn đỏ, dừng do ùn tắc, ngày/đêm. ROI là vùng đường cần phân tích, không phải nhãn ùn tắc.

## 2. Cấu trúc dữ liệu và vai trò từng tệp

| Thành phần | Vị trí hoặc bảng | Vai trò |
| --- | --- | --- |
| Ảnh archive ban ngày và đêm | `data/archive/daytime`, `data/archive/nighttime` | Dữ liệu nguồn chỉ đọc; archive có tệp YOLO `.txt` đi kèm. |
| Ảnh thực địa DS | `data/image/ds` | Nguồn ưu tiên để người duyệt tạo Gold Set ảnh. |
| Metadata ảnh | MySQL `images`, `cameras` | Nguồn, camera, ảnh đại diện, hash, độ mờ, độ sáng, trạng thái chất lượng. |
| Khung xe | MySQL `vehicle_annotations` | Tọa độ YOLO chuẩn hóa, lớp 0–3, nguồn `yolo_archive`, `yolo_auto`, `manual`. |
| Nhãn cấp ảnh | MySQL `congestion_labels` | PCU, diện tích khung hợp, mức 0/1/2, `label_source`, người và thời gian duyệt. |
| Chia tập | MySQL `dataset_splits`; `data/processed/manifests/<version>/` | Danh sách train, val, test, external_test theo phiên bản. |
| ROI camera và kết quả | `camera_rois`, `inference_jobs`, `video_congestion_events` | Vùng đường và lịch sử suy luận. |
| Video Gold | `data/videos/gt.csv` và video gốc | Đã có manifest; chưa xác minh người duyệt và độ phủ, chưa có giao diện gán nhãn video riêng. |
| Sản phẩm sinh ra | `data/processed/`, `outputs/` | Manifest, checkpoint, hình/video trực quan, báo cáo. |

Không ghi đè ảnh/video gốc. Sao lưu MySQL và giữ nguyên ID trước các thao tác chỉnh sửa hàng loạt. Không để mật khẩu trong tài liệu, manifest hay đường dẫn RTSP công bố.

## 3. Môi trường và thư viện chuẩn bị

Chuẩn bị Windows, Python tương thích với mã dự án (README hiện dùng 3.14), MySQL local, dung lượng lưu dữ liệu và GPU nếu muốn train đầy đủ. Tại thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Điền `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME` vào `.env`, kiểm tra MySQL đang chạy, rồi mới chạy `python -m src.cli init-db`. Lệnh này tạo schema và seed bốn loại xe; chỉ chạy trên database đã xác định đúng. `configs/default.yaml` chứa ngưỡng chất lượng, PCU, lưới diện tích và tỷ lệ split; `configs/inference.yaml` chứa model suy luận, ROI và ngưỡng video. Lưu bản chụp hai tệp cấu hình khi lập thực nghiệm để kết quả tái lập được.

| Thư viện trong `requirements.txt` | Công dụng chính |
| --- | --- |
| NumPy | Mảng số và chỉ số đánh giá. |
| Pillow, OpenCV | Đọc ảnh/video, chỉ số ảnh, vẽ và ghi kết quả. |
| PyMySQL | Truy cập MySQL. |
| PyYAML | Đọc cấu hình YAML. |
| PyTorch, torchvision | CNN và MLP. |
| Ultralytics | YOLO phát hiện xe, tracking ByteTrack/BoT-SORT, train và xuất ONNX. |
| ONNX Runtime, onnx | Chạy và kiểm tra mô hình ONNX. |

Khi tạo riêng tài liệu Word này dùng `python-docx`; thư viện đó không nằm trong runtime ITS và không cần cài cho ứng dụng.

## 4. Mô hình AI và quy ước nhãn

| Thành phần | Model/cách tính | Tình trạng và cách dùng |
| --- | --- | --- |
| Detector mặc định | `yolo11n.pt` COCO qua Ultralytics | Gợi ý khung xe; chất lượng ban đêm/Việt Nam chưa có Gold bbox để xác nhận. COCO motorcycle 3→0, car 2→1, bus 5→2, truck 7→3. |
| Detector tùy chọn | YOLO11s bốn lớp `.pt`/`.onnx` | Có script train GPU và benchmark; weights Việt Nam chỉ dùng khi đã train/kiểm định. |
| CNN ảnh | MobileNetV3 Small, ResNet18, EfficientNet B0, ConvNeXt Tiny | Transfer learning từ ảnh theo manifest; checkpoint lưu backbone, kích thước và split. ConvNeXt 384 mới được smoke train. |
| Hybrid ảnh | MLP 9 đặc trưng toàn ảnh | Đếm bốn lớp, tổng xe, PCU, diện tích hợp bbox, ngày/đêm, PCU/xe. Train trên nhãn proxy; cần kiểm định Gold độc lập. |
| Suy luận ảnh mặc định | Detector + quy tắc ROI | Khi không truyền checkpoint hybrid hợp lệ. Điểm mức 2 là score chưa hiệu chuẩn, không gọi là xác suất thực địa. |
| Video | Detector + ByteTrack, chỉ số chuyển động, cửa sổ thời gian và hysteresis | Xuất mức 0/1/2 theo thời gian; đếm xe qua vạch bằng track ID. Không thể xác nhận chất lượng nếu thiếu video GT. |

Bốn lớp phương tiện thống nhất: `0 xe máy` (PCU 0,25), `1 ô tô` (1,0), `2 xe buýt` (2,0), `3 xe tải` (2,5). Một bbox lưu theo YOLO `(x_center, y_center, width, height)` chuẩn hóa 0–1; mỗi box phải nằm trong ảnh và chỉ bao một xe. Không suy diễn xe bị khuất hoàn toàn. Ghi thiếu/khó phân biệt vào nhật ký duyệt để xử lý nhất quán.

Mức cấp ảnh: `0 thông thoáng`, `1 đông đúc`, `2 đông đặc`. Nhãn nhị phân bằng 1 **chỉ** khi mức 2; mức 0/1 cho nhãn nhị phân 0. Các mô tả này là rubric đang hiển thị ở giao diện. Để dùng làm Gold về **ùn tắc thực địa**, người đánh nhãn phải thống nhất thêm quy tắc quan sát chuyển động/thời gian; một ảnh đơn lẻ thường không đủ phân biệt dừng đèn đỏ với ùn tắc. Trường hợp không đủ căn cứ nên đánh dấu cần thảo luận, không ép xác nhận Gold.

## 5. Chuẩn bị và làm sạch ảnh tĩnh

1. Giữ nguyên `data/archive` và `data/image/ds`, kiểm tra cấu trúc tên và quyền đọc. Ảnh hỏng, mờ, quá tối/quá sáng chỉ được đánh dấu chất lượng trong DB.
2. Chạy `python -m src.cli ingest`. Mã đọc ảnh, kích thước, SHA-256, độ mờ (phương sai Laplacian), độ sáng và thông tin camera/frame. Archive ban đêm có class ID lệch 4–7, được chuẩn hóa về 0–3. Kiểm tra tổng số ảnh và bbox sau ingest; không mặc định mọi nhãn archive đã là Gold.
3. Với ảnh DS chưa có bbox, chạy `python -m src.cli autolabel-ds --weights yolo11n.pt --conf 0.25`. Đây là **đề xuất tự động**, lưu `source='yolo_auto'`; người duyệt phải nhìn lại từng xe, nhất là đêm, vật che khuất, xe sát mép và xe máy nhỏ.
4. Chạy `python -m src.cli compute-labels --rule-version v1_pcu_area`. Mã cộng PCU, diện tích hợp các bbox trên lưới 100×100 rồi lấy phân vị p50/p75 theo camera nếu có đủ 100 ảnh đại diện; trường hợp ít ảnh dùng nhóm điều kiện sáng. Kết quả là `rule_auto` mật độ biểu kiến.
5. Kiểm tra ảnh đại diện và hash trước split: bản Roboflow `.rf.` có thể cùng khung hình với bản khác. Không chia ngẫu nhiên từng tệp ảnh rồi để cùng `base_frame_id` lọt qua train/test.

## 6. Quy trình làm ảnh Gold trên giao diện

### 6.1 Chuẩn bị buổi duyệt

Khởi động MySQL, chạy `python -m src.cli review-ui --port 8765`, mở `http://127.0.0.1:8765`. Giao diện chỉ mở local. Chọn **Nguồn ảnh = DS thực tế**, **Trạng thái = Chưa duyệt**. Duyệt các ảnh có chất lượng `valid`; người duyệt cần có mã/tên nhất quán. Chốt trước rubric 0/1/2, cách xử lý dừng đèn đỏ, ảnh mờ/che khuất, ảnh ngoài đường và cách giải quyết bất đồng; lưu rubric phiên bản và nhật ký quyết định bên ngoài UI nếu nhóm cần kiểm toán.

### 6.2 Duyệt khung xe cấp đối tượng

Quan sát ảnh gốc và các khung đã có. Với xe bị bỏ sót, chọn loại xe, kéo từ một góc đến góc đối diện trên canvas để tạo khung trắng nháp, kiểm tra vị trí rồi bấm **Lưu khung mới**. Không vẽ gộp nhiều xe trong một khung; tránh khung gần trùng. Server từ chối box vượt mép, quá nhỏ hoặc có IoU từ 0,85 với khung có sẵn. Bản hiện tại hỗ trợ **thêm** box; việc xóa/sửa box sai cần quy trình kiểm tra và công cụ phù hợp trước khi tuyên bố toàn bộ bbox Gold. Nếu một khung `yolo_auto` sai lớp/vị trí mà giao diện chưa sửa được, ghi lỗi và không xác nhận rằng bbox ảnh đã hoàn chỉnh.

Sau khi chỉnh box, giao diện cảnh báo PCU/diện tích có thể cũ. Chạy lại `python -m src.cli compute-labels --rule-version v1_pcu_area` **trước khi tạo split mới**. Nhãn cấp ảnh đã `manual_verified` được giữ nguyên; chỉ các chỉ số/bản proxy được cập nhật. Kiểm tra lại thông số và ảnh sau cập nhật.

### 6.3 Duyệt nhãn cấp ảnh

Đánh giá trực tiếp toàn cảnh và ROI đường liên quan; PCU/nhãn quy tắc là gợi ý. Chọn mức 0/1/2 theo rubric đã chốt, nhập tên người duyệt, tick **Tôi đã xem ảnh và tự xác nhận**, rồi bấm **Lưu nhãn đã kiểm duyệt**. Server ghi `label_source='manual_verified'`, người và thời điểm duyệt; nếu dữ liệu đổi ở cửa sổ khác, giao diện buộc tải lại. Duyệt thêm ngẫu nhiên một phần ảnh đã xác nhận; ảnh bất đồng cần người thứ hai quyết định theo rubric. Cần giữ danh sách ảnh chưa quyết định ngoài Gold thay vì ép nhãn.

Có thể dùng CSV cho kiểm duyệt **nhãn cấp ảnh**: `python -m src.cli export-review --output data/processed/review_ds.csv --limit 300`; chỉ với dòng đã xem thực sự, đặt `review_confirmed=1` và sửa `congestion_level`/`congestion_binary` nhất quán; nhập bằng `python -m src.cli import-review --input data/processed/review_ds.csv --reviewer <ma_nguoi_duyet>`. CSV này không chứng nhận từng bbox.

### 6.4 Khóa Gold và kiểm tra trước đánh giá

Sau khi đã duyệt đủ ảnh DS, chạy `python -m src.cli split-export --split-version v2_gold --strategy group_frame`. `v2_gold` là tên ví dụ; nếu đã tồn tại, chọn phiên bản mới, không ghi đè. Chỉ DS có `manual_verified` mới vào `external_test`; ảnh archive vào train/val/test theo nhóm. Kiểm tra ảnh DS và hash không trùng train, thống kê số lượng từng mức, ngày/đêm, camera, và ghi lại hash manifest. Giữ `external_test` để **đánh giá cuối**, không train ConvNeXt, fine-tune YOLO, chọn checkpoint hoặc chỉnh ngưỡng trên tập này. Nếu muốn phát triển model bằng ảnh DS, tách trước một tập DS dev khác độc lập.

## 7. Đánh nhãn video Gold theo thời gian

### 7.1 Chọn và lưu clip

Chọn clip nguyên gốc có ngày/đêm, nhiều góc camera, cảnh thông thoáng, đông đúc, ùn tắc kéo dài, dừng đèn đỏ, mưa/che khuất nếu có. Khuyến nghị mỗi clip có mã, camera, thời gian ghi, FPS, độ phân giải, thời lượng, nguồn và hash SHA-256 trong sổ quản lý. Không cắt cùng một sự kiện thành nhiều clip rồi đặt ở train và test khác nhau. Che thông tin cá nhân nếu cần và giới hạn người truy cập file.

### 7.2 Chốt rubric video trước khi gắn nhãn

Gán **mức quan sát** 0/1/2 theo lưu lượng, chiếm dụng đường, tốc độ và thời gian dừng. Mức 2 cần là đông đặc/kẹt kéo dài theo rubric đã chốt; dừng ngắn do đèn đỏ không tự động là mức 2. Ghi `scenario=red_light` cho khoảng đèn đỏ để đo báo nhầm. Các tình huống tắc do tai nạn, xe đỗ, camera rung và thiếu sáng nên có mã scenario riêng trong sổ hướng dẫn. Không để model tự viết nhãn Gold cho chính dữ liệu đánh giá.

### 7.3 Thao tác gắn nhãn

Mở clip bằng công cụ xem video có mốc thời gian chính xác (ví dụ trình phát hỗ trợ tua frame). Ghi khoảng nửa mở `[start_sec, end_sec)` cho **toàn bộ** clip, gồm cả mức 0. Khi chuyển mức, tua lại vài giây để xác định điểm đổi; hai người duyệt độc lập một phần clip và giải quyết bất đồng. Ghi thời điểm bằng giây theo đồng hồ video, không theo thời gian hệ thống. Video ngắn hơn thời gian xác nhận ùn tắc của thuật toán vẫn có thể dùng thử đầu vào, nhưng không đủ để đánh giá đầy đủ phát hiện sự kiện kéo dài.

Mẫu `data/videos/gt.csv` theo cột dự kiến của CLI:

```csv
video_path,start_sec,end_sec,congestion_level,scenario
data/videos/cam01_001.mp4,0,12.4,0,free_flow
data/videos/cam01_001.mp4,12.4,37.8,1,dense
data/videos/cam01_001.mp4,37.8,71.2,2,jam
data/videos/cam02_001.mp4,0,18.0,0,red_light
```

Mỗi `video_path` phải tồn tại, các khoảng tăng dần, không âm, không chồng lấn, không có lỗ hổng từ 0 đến hết clip; `congestion_level` chỉ 0, 1, 2. Bổ sung một sổ metadata riêng cho reviewer, ngày duyệt, rubric version, camera, hash và ghi chú bất đồng vì schema CSV hiện chưa chứa các cột này. Nếu dùng ROI, lưu polygon chuẩn hóa 0–1 gắn với camera và phiên bản đánh giá; ROI không thay đổi giữa các lần so sánh model trên cùng clip.

### 7.4 Trạng thái công cụ hiện tại

Ứng dụng `app-ui` cho phép tải video, vẽ ROI và xem sự kiện suy luận; **chưa có giao diện chuyên dụng để gắn nhãn từng đoạn thời gian và xuất `gt.csv`**. Checkout hiện có `data/videos/gt.csv` và lệnh `evaluate-video`, nhưng chưa có bằng chứng người duyệt độc lập hoặc xác nhận mỗi đoạn phủ hết clip. Bộ ghép sự kiện hiện tính là trùng chỉ cần giao thời gian dương, chưa áp dụng ngưỡng IoU ≥ 0,5. Cần sửa/khóa quy tắc so khớp, kiểm tra manifest rồi mới dùng event F1 làm bằng chứng nghiệm thu.

## 8. Quy trình xử lý và suy luận video

Chạy thử clip bằng `python -m src.cli predict-video --input <clip.mp4> --max-seconds 60 --save-vis outputs/<ten>.mp4`. Pipeline đọc frame bằng OpenCV, lấy mẫu mục tiêu khoảng 5 FPS, chạy YOLO và ByteTrack, lọc xe trong ROI, tính PCU và diện tích chiếm dụng, ước lượng tốc độ từ track, tỷ lệ xe dừng và số xe vượt vạch ảo. Bộ phân tích thời gian dùng cửa sổ 15 giây, xác nhận mức 2 sau thời gian cấu hình (mặc định 25 giây), rồi xuất timeline, sự kiện và video có lớp phủ. File RTSP/webcam phải có `--max-seconds` hữu hạn; không ghi URL chứa mật khẩu vào manifest. Cấu hình vạch đếm `line_y=0.65` cần hiệu chỉnh theo camera; số xe qua vạch là chỉ số phụ, không thay Gold ùn tắc.

Trước khi đánh giá nhiều video, đối chiếu FPS/timestamp video gốc, kiểm tra clip đầu/cuối, ROI, track bị mất/chuyển ID và video đầu ra thực sự phát được trên trình duyệt. Pipeline hiện ghi MP4 bằng codec `mp4v`; một số trình duyệt không giải mã được, nên cần xác nhận playback hoặc chuyển sang H.264 khi bàn giao giao diện. So sánh model trên **cùng** clip, ROI, FPS và quy trình chọn ngưỡng; không thay đổi điều kiện giữa hai lượt rồi kết luận model tốt hơn.

## 9. Chia tập, huấn luyện và kiểm định

| Bước | Lệnh hoặc thao tác | Điều kiện ra |
| --- | --- | --- |
| Chia ảnh proxy | `python -m src.cli split-export --split-version <version> --strategy group_frame` | Không trùng hash/frame giữa train, val, test; DS đã duyệt ở external_test. |
| Train CNN | `python -m src.cli train --split-version <version> --backbone convnext_tiny --img-size 384 --epochs <N> --run-name <run>` | Có seed, cấu hình, checkpoint và kết quả val/test; không dùng external_test để chọn model. |
| Train hybrid | `python -m src.cli train-hybrid --split-version <version> --run-name <run> --epochs 25` | Checkpoint có schema đặc trưng và snapshot SHA-256; kết quả proxy chỉ phản ánh việc học nhãn quy tắc. |
| Xuất YOLO | `python -m src.cli export-yolo --split-version <version> --output <thu_muc>` | Kiểm tra class 0–3, file ảnh/nhãn, không trộn external_test vào train. |
| Fine-tune detector | `python scripts/colab_train_yolo.py --data <dataset.yaml> --epochs 40 --imgsz 640 --device 0 --name <run>` | GPU Colab/Kaggle, weights `.pt` và `.onnx`; cần bbox Gold riêng để đo recall. |
| Đánh giá ảnh Gold | `python -m src.cli evaluate-hybrid --split-version v2_gold --hybrid-checkpoint <checkpoint>` | Chỉ external_test DS `manual_verified`, kiểm tra không trùng train, báo cáo đầu cuối. |
| Đánh giá video Gold | `python -m src.cli evaluate-video --manifest data/videos/gt.csv` | Lệnh đã có; cần xác minh GT, phủ clip và quy tắc ghép sự kiện trước nghiệm thu. |

Với ảnh, báo cáo confusion matrix 3 mức, binary precision/recall/F1/AUC mức 2, số mẫu theo camera và ngày/đêm. Với video, báo cáo F1 theo frame lấy mẫu, event precision/recall/F1 theo giao thời gian (IoU và ngưỡng phải cố định trước), tỷ lệ clip đèn đỏ báo nhầm, độ trễ phát hiện và clip lỗi. Không dùng kết quả thử 1–2 clip hoặc checkpoint train 1 epoch để công bố chất lượng. Mục tiêu F1/AUC là tiêu chí cần đo, không phải giá trị được bảo đảm trước.

## 10. Vận hành bản local và kiểm tra cuối

Chạy giao diện phân tích bằng `python -m src.cli app-ui --port 8780`, mở `http://127.0.0.1:8780`; chạy giao diện duyệt nhãn bằng `python -m src.cli review-ui --port 8765`. Tại app phân tích, tải ảnh/video, chọn hoặc vẽ ROI rồi đọc số xe/PCU/mức, timeline và lịch sử. Kết nối MySQL tạm lỗi có thể làm kết quả không lưu vào lịch sử. Trước khi bàn giao: chạy `python -m unittest discover -s tests -v`; kiểm thử thực trên browser, file ảnh ngày/đêm, video dài, cảnh đèn đỏ, ROI tự vẽ và báo cáo Gold. Lưu version của model, manifest, cấu hình và kết quả QA cùng mỗi lần nghiệm thu.

**Tình trạng tại thời điểm rà soát:** bản local đã có ảnh/video inference và UI review ảnh; Gold ảnh chưa đủ. Đã có manifest video `data/videos/gt.csv`, nhưng chưa xác minh nguồn nhãn, độ phủ và quy tắc ghép sự kiện để xác nhận độ đúng thực địa. Không coi QA cũ cho pipeline ảnh là QA của toàn bộ phần video mới.

## 11. Nguồn đối chiếu trong dự án

`README.md`; `.ai-workflow/01-plan-and-spec.md`; `.ai-workflow/02-codex-review.md`; `.ai-workflow/03-qa-report.md`; `configs/default.yaml`; `configs/inference.yaml`; `requirements.txt`; `src/cli.py`; `src/review/server.py`; `src/review/static/index.html`; `src/data/{ingest,autolabel_ds,labeling,split_export,export_yolo}.py`; `src/models/{train,hybrid_image,evaluate_hybrid}.py`; `src/video/{pipeline,evaluate_video,temporal}.py`; `sql/schema.sql`; `sql/schema_v2.sql`.
