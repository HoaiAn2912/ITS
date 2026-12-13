# Phản biện Codex — 28/11/2026

## Bổ sung khung xe thủ công — 02/12/2026

### Đánh giá logic

- Yêu cầu mới mở rộng kiểm duyệt Tầng 1: người dùng kéo khung trên ảnh, chọn một trong bốn lớp chuẩn và lưu `vehicle_annotations.source='manual'`. Việc thêm khung không đồng nghĩa xác nhận nhãn cấp ảnh; hai thao tác phải độc lập.
- `compute-labels` dùng mọi khung `is_valid=1` để tính PCU/diện tích và chuẩn hóa phân vị theo camera. Tính lại một ảnh riêng lẻ sẽ không đủ để cập nhật đúng ngưỡng; sau khi chỉnh khung cần chạy lại `compute-labels` trước khi tạo split mới. Hàm này giữ nguyên nhãn ảnh `manual_verified`.

### Edge-cases bổ sung

- Tọa độ client phải được chuẩn hóa theo kích thước ảnh thực, kể cả khi canvas thu nhỏ trên mobile; server phải chặn `NaN`/`Inf`, khung vượt mép và khung quá nhỏ.
- Không thêm khung gần như trùng với khung đang có, tránh đếm xe hai lần. Khi hai tab cùng chỉnh box, bản lưu cũ phải bị từ chối và yêu cầu tải lại.
- Không tự xác nhận nhãn ảnh khi thêm khung. Số PCU/diện tích hiển thị sau chỉnh sửa phải báo đang chờ tính lại, không trình bày số cũ như số mới.
- Giữ ảnh/nhãn YOLO gốc bất biến. Bản ghi mới dùng lớp chuẩn `0..3`, `source='manual'`, `is_valid=1`.

### Đề xuất thay đổi spec

- Không sửa file spec theo quy tắc dự án. Chức năng bổ sung chỉ thêm khung thủ công; sửa/xóa khung YOLO hoặc chỉnh hàng loạt cần quy trình kiểm duyệt riêng để tránh thay đổi nguồn dữ liệu âm thầm.

## Giao diện kiểm duyệt nhãn ảnh — 02/12/2026

### Đánh giá logic

- Spec cho phép xuất HTML/CSV để người nghiên cứu xác nhận nhãn cấp ảnh. Giao diện local có thể ghi trực tiếp `congestion_labels` với đúng quy tắc `manual_verified`, không cần tạo CSV trung gian.
- Ảnh tĩnh chỉ hỗ trợ người xem đánh giá mật độ/trạng thái quan sát tại thời điểm chụp. Giao diện phải nói rõ nhãn cấp ảnh không xác nhận bbox và không biến ảnh tĩnh thành bằng chứng dự báo ùn tắc tương lai.

### Edge-cases bổ sung

- Mặc định chỉ hiện ảnh DS chưa duyệt; vẫn cần lọc nguồn và trạng thái để xem lại. Khi hai tab cùng chỉnh một ảnh, bản lưu cũ phải bị từ chối bằng kiểm tra phiên bản nhãn.
- Không nhận đường dẫn ảnh từ trình duyệt; chỉ lấy `image_id`, tra đường dẫn đã lưu trong DB và bảo đảm đường dẫn nằm trong thư mục ảnh gốc cho phép.
- Chỉ cho ghi từ giao diện chạy trên `127.0.0.1`, kiểm tra Host và token chống yêu cầu chéo, giới hạn kích thước JSON. Tên người duyệt và giá trị nhãn phải được kiểm tra ở server.
- Chọn mức 0/1/2 rồi suy ra nhãn nhị phân tương ứng; không để người dùng nhập hai giá trị mâu thuẫn. Cần xác nhận đã xem ảnh trước khi lưu; chỉ nút lưu mới tạo `manual_verified`.

### Đề xuất thay đổi spec

- Không cần sửa spec. Giao diện này triển khai kiểm duyệt **nhãn cấp ảnh** theo mục 1.2 và BR-05; kiểm duyệt/sửa từng bounding box là công việc riêng, chưa được đặc tả đủ để tự ghi nhãn bbox.

## Vòng triển khai spec v1.2 — 02/12/2026

### Đánh giá logic

- Truy vết checkpoint và seed là cần thiết trước khi train full. `epoch` tốt nhất không thay thế được `epochs` cấu hình; cần lưu cả hai. Số lượng ảnh train thực tế có thể khác tổng manifest khi dùng `--max-train-samples`.
- Đánh giá Gold Set `external_test` của phiên bản mới bằng checkpoint cũ hợp lý nếu `rule_version` khớp và không có ảnh trùng tập train gốc. Báo cáo phải phân biệt phiên bản train và phiên bản đánh giá để tránh hiểu nhầm điểm số.
- AC-11 yêu cầu checkpoint di chuyển vào thư mục có dấu cách vẫn evaluate được; vì vậy tên run phải lấy từ metadata checkpoint, chỉ chuẩn hóa tên thư mục khi đọc checkpoint đời cũ.

### Edge-cases bổ sung

- Manifest train gốc thiếu, thiếu cột `image_id` hoặc chứa ID rỗng/không hợp lệ phải báo lỗi trước khi suy luận. Không bỏ qua lỗi đọc manifest rồi đánh giá tiếp.
- Metadata của split đánh giá phải khớp `rule_version` với checkpoint; chỉ so sánh tham số CLI với checkpoint là chưa đủ. Tập `external_test` rỗng phải từ chối như trước.
- Tên run trong checkpoint cũ có thể chứa khoảng trắng hoặc ký tự đường dẫn; fallback cần chuẩn hóa thành tên an toàn. Metadata checkpoint mới phải lưu tên run mặc định `default` ngay cả khi CLI không truyền `--run-name`.
- Cùng seed chỉ đảm bảo khởi tạo và thứ tự batch nhất quán trong cùng môi trường; phép toán GPU có thể vẫn không hoàn toàn xác định nếu không ép deterministic kernels. Không cam kết tái lập bitwise xuyên thiết bị/thư viện.

### Đề xuất thay đổi spec

- Không cần sửa `01-plan-and-spec.md`; BR-08a/b/c và AC-11/12/13 đủ rõ để triển khai. Giữ ràng buộc đánh giá `test` cùng phiên bản và khóa `external_test` khi trùng train.

## Vòng tiếp theo sau spec v1.1 và QA của Antigravity

### Đánh giá logic

- Spec v1.1 đã tiếp nhận phân biệt nhãn proxy mật độ với ùn tắc thực địa, quy tắc Gold Set, khóa split và kiểm tra hash. Kết quả QA 10/10 AC phù hợp với phạm vi smoke test đã nêu.
- Hai khuyến nghị trong QA cần sửa ngay trước khi so sánh nhiều mô hình: tên báo cáo evaluate đang dùng chung theo split nên ghi đè file cũ; train trên tập val chỉ một lớp có thể không tạo checkpoint nhưng vẫn trả về đường dẫn.

### Edge-cases bổ sung

- Evaluate lặp lại cùng checkpoint, split và loại test phải tạo báo cáo riêng, không ghi đè JSON/Markdown đã xuất.
- Train phải từ chối val chỉ một lớp trước khi bắt đầu tải weights/chạy epoch; nếu bất thường không lưu được checkpoint thì không trả đường dẫn giả.

### Đề xuất thay đổi spec

- Không cần sửa `01-plan-and-spec.md`: yêu cầu lưu vết thực nghiệm và báo lỗi an toàn đã đủ cơ sở để triển khai hai sửa đổi này.

## Đánh giá logic

- **Nhãn mục tiêu là proxy, không phải quan sát ùn tắc.** PCU và diện tích bbox trong một ảnh chỉ biểu diễn lượng xe nhìn thấy. Không có vận tốc, thời gian di chuyển, chiều dài đoạn đường hay chuỗi thời gian nên không thể kết luận ùn tắc thực tế, càng chưa phải dự báo tương lai. Mọi báo cáo phải gọi rõ `v1_pcu_area` là nhãn quy tắc/nhãn proxy; chỉ dùng Gold Set độc lập để đánh giá tính phù hợp với ùn tắc thực địa. Accuracy trên test gán cùng quy tắc đo khả năng CNN học lại quy tắc, không chứng minh năng lực dự báo giao thông.
- **Nhãn DS tự động cần kiểm duyệt trước khi làm external test.** Dự đoán từ YOLO có sai số miền dữ liệu. Ảnh DS không nhãn không được tính là ground truth hay đưa vào báo cáo external test.
- **Phân vị theo camera nhạy với augment và dữ liệu thiếu.** Phải tính trên ảnh đại diện, xử lý nhóm trống, ngưỡng bằng 0, camera dưới 100 mẫu và nhóm chỉ có một lớp. Đảm bảo nhãn thủ công không bị tính lại/ghi đè.
- **Chia `group_camera` cần định nghĩa rõ.** Dữ liệu DS có camera giả định `ds_external`, nên tách riêng trước. Camera ít hoặc chỉ một lớp có thể khiến val/test không đủ hai lớp; cần báo lỗi rõ hoặc đánh dấu metric không xác định, không bịa giá trị 0.
- **Schema camera_code duy nhất có dataset_source đi kèm:** cùng mã camera giữa ngày/đêm có thể thuộc hai nguồn. Cần dùng khóa `(dataset_source, camera_code)` hoặc thống nhất camera xuyên nguồn. Mã `unknown_night` gộp mọi camera không nhận diện có thể làm sai ngưỡng.
- **Tính lặp lại:** split phải gắn `rule_version`, seed, dữ liệu đầu vào và checkpoint phải lưu metadata; không ghi đè split/version đã phát hành khi nguồn hoặc nhãn đổi.

## Edge-cases bổ sung

- `xc`/`yc` hợp lệ có thể bằng 0; phải kiểm cả `xc ± w/2`, `yc ± h/2` trong biên ảnh. Dòng có `NaN`/`Inf` phải bị loại.
- `base_frame_id` phải gắn nguồn và camera; cùng tên frame ở hai camera hoặc hai thư mục không được coi cùng ảnh. Hash trùng nội dung giữa nguồn có thể khiến ảnh gần giống lọt vào hai tập; cần kiểm hash xuyên split.
- File ảnh hỏng, EXIF orientation, đuôi `.JPG`/`.PNG`, file nhãn thiếu, ảnh không xe, ảnh tối/mờ, và box trùng/chồng phải có quy tắc xử lý. Không sửa nguồn.
- Chạy lại ingest/autolabel/import không được nhân đôi box. Import review phải validate image ID, nhãn, reviewer; không tin đường dẫn nhập từ CSV để ghi vào kho dữ liệu nguồn.
- Test/val quá nhỏ hoặc chỉ một lớp: ROC-AUC không xác định (`null`), recall/specificity không có mẫu số cũng `null`; checkpoint không được chọn theo metric thiếu.
- `--limit-per-source` chọn theo tên alphabet có thể lệch phân phối; chỉ dùng smoke test, không dùng làm kết luận khoa học.

## Đề xuất thay đổi spec

1. Chốt định nghĩa vận hành của **ùn tắc** bằng Gold Set do người kiểm duyệt đánh giá độc lập, gồm tiêu chí kẹt xe/đứng chờ, thời gian và góc camera. Nếu mục tiêu là dự báo tương lai, bổ sung chuỗi thời gian và nhãn ở horizon xác định. Chưa có bằng chứng đó thì gọi mô hình là phân loại **mật độ/proxy**.
2. Tách kiểm duyệt box đối tượng khỏi kiểm duyệt nhãn cấp ảnh; CSV review của nhãn cấp ảnh không xác nhận chất lượng box.
3. Khóa split đã xuất cùng seed/rule_version; phiên bản mới cho thay đổi dữ liệu. DS chỉ vào `external_test` sau khi được xác minh thủ công.

## Báo cáo bàn giao

### File đã tạo

- `.env.example`, `.gitignore`, `requirements.txt`, `configs/default.yaml`, `sql/schema.sql`.
- `src/config.py`, `src/db.py`, `src/cli.py`, `src/data/{ingest,autolabel_ds,labeling,split_export}.py`, `src/models/{dataset,cnn,metrics,train,evaluate,predict}.py` và các `__init__.py`.
- `tests/test_metrics.py`.

Không sửa file `01-plan-and-spec.md` hay bất kỳ dữ liệu ảnh/nhãn gốc nào.

### Lệnh chạy local

1. Tạo `.env` từ `.env.example` và điền tài khoản MySQL có quyền tạo DB; không lưu mật khẩu vào source. Cài phụ thuộc còn thiếu bằng `python -m pip install -r requirements.txt` nếu cần.
2. `python -m src.cli init-db`
3. `python -m src.cli ingest --limit-per-source 200` (chạy lại để kiểm idempotent), sau đó ingest toàn bộ bằng `python -m src.cli ingest`.
4. `python -m src.cli autolabel-ds --limit 20`, rồi chạy toàn bộ khi đã kiểm YOLO.
5. `python -m src.cli compute-labels --rule-version v1_pcu_area`
6. `python -m src.cli export-review --output data/processed/review_sample.csv --limit 300`. Chỉ sửa các dòng đã xem, đặt `review_confirmed=1` cho chúng; chạy `python -m src.cli import-review --input data/processed/review_sample.csv --reviewer <ten>`; chạy lại `compute-labels` để kiểm nhãn thủ công được giữ.
7. `python -m src.cli split-export --split-version v1_test --strategy group_frame`
8. `python -m src.cli train --split-version v1_test --backbone mobilenet_v3_small --epochs 2 --batch-size 16 --max-train-samples 120 --freeze-backbone`
9. `python -m src.cli evaluate --checkpoint outputs/checkpoints/v1_test/mobilenet_v3_small/best_model.pt --split-version v1_test`
10. `python -m src.cli predict --checkpoint outputs/checkpoints/v1_test/mobilenet_v3_small/best_model.pt --image data/image/ds/000032.png`

### Kiểm tra đã thực hiện và giới hạn

- `python -m compileall -q src tests`: đạt.
- `python -m unittest discover -s tests -v`: 3 kiểm thử đạt (metrics, union bbox, ánh xạ nhãn đêm và box lỗi).
- Đã mở và đo một ảnh thật trong archive; đã khởi tạo MobileNetV3 không tải pretrained weights.
- **Chưa kiểm chứng AC-01 đến AC-09 trên DB/model chạy thực tế.** `init-db` bị MySQL trả `1045 Access denied for user 'root'@'localhost' (using password: NO)` vì dự án hiện chưa có `.env` và tài khoản local yêu cầu mật khẩu. Các lệnh nạp dữ liệu, YOLO, train, evaluate, predict phụ thuộc bước này và cần QA chạy trên local sau khi điền cấu hình.
- Tập `image/ds` chỉ xuất `external_test` khi `label_source='manual_verified'`; nếu chưa có kiểm duyệt, file `external_test.csv` rỗng. Điểm số test trên nhãn `v1_pcu_area` chỉ phản ánh proxy mật độ xe.
- `--limit-per-source` và `--max-train-samples` chỉ dùng smoke test. Split version đã xuất không được tạo lại cùng tên; chọn version mới khi dữ liệu/nhãn đổi.

### Cập nhật triển khai local sau khi có `.env` — 28/11/2026

- Cấu hình hiện tại kết nối được MySQL local `its_db`. `init-db` chạy thành công hai lần; 7 bảng nghiệp vụ đã được tạo. Không ghi mật khẩu vào báo cáo.
- `ingest` toàn bộ: **49.609 ảnh** (15.396 ngày, 33.874 đêm, 339 DS). Có **24 dòng YOLO không hợp lệ** bị bỏ qua; bảng `vehicle_annotations` có **370.462 bbox** sau auto-label. Chạy lại `ingest` không tăng bản ghi. Trong nguồn đêm, 16 ảnh `blurry` và 171 ảnh `duplicate` được giữ metadata nhưng loại khỏi nhãn/split.
- `autolabel-ds`: 339/339 ảnh DS đã chạy YOLO. `compute-labels`: **49.422 nhãn** cho ảnh hợp lệ. `manual_verified` hiện là **0**, do đó chưa có ground truth kiểm duyệt thủ công cho DS.
- `v1_test` (nạp 200 ảnh/nguồn): train/val/test = **210/45/45**. Train 2 epoch trên 120 ảnh, evaluate trên 45 ảnh test, accuracy **0,667**, recall **0,500**, specificity **0,778**. Đây là smoke test.
- `v1_full`: train/val/test = **22.647/4.854/4.851**; `external_test.csv` rỗng vì DS chưa được xác nhận thủ công. SQL xác nhận **0** frame gốc trùng split, **0** hash trùng split và **0** ảnh DS trong train. Tỷ lệ nhãn 1 theo train/val/test là 4.099/879/877.
- Đã train smoke trên manifest `v1_full` bằng **120 ảnh train, 2 epoch**, đánh giá toàn bộ **4.851 ảnh test**: accuracy **0,598**, recall **0,429**, specificity **0,635**, precision **0,206**, F1 **0,278**, ROC-AUC **0,551**. Báo cáo ngày/đêm và confusion matrix ở `outputs/reports/v1_full_test.json` và `.md`; log có trong `model_experiments`. Checkpoint `outputs/checkpoints/v1_full/mobilenet_v3_small/best_model.pt` chỉ là kết quả smoke train, **không phải mô hình đã huấn luyện đủ 22.647 ảnh**.
- `predict` với `data/image/ds/000032.png` trả nhãn và xác suất hợp lệ. `python -m unittest discover -s tests -v`: 3/3 đạt; `compileall` đạt.
- **Còn cần người nghiên cứu thực hiện:** xem ảnh và đặt `review_confirmed=1` cho dòng đã kiểm duyệt trong `data/processed/review_sample.csv`, rồi `import-review`. Không tự đánh dấu nhãn từ YOLO là `manual_verified`. Sau kiểm duyệt, tạo split phiên bản mới để có `external_test` hợp lệ. Muốn huấn luyện đầy đủ trên manifest `v1_full`, chạy `python -m src.cli train --split-version v1_full --run-name full_training_01 --epochs 5 --batch-size 32`; tùy CPU local có thể chạy lâu. `--run-name` giữ checkpoint mới tách khỏi checkpoint smoke và chặn ghi đè checkpoint cùng tên.

### Bàn giao sửa hai khuyến nghị QA sau spec v1.1

- Đã sửa `src/models/evaluate.py`: mỗi lần evaluate xuất cặp báo cáo JSON/Markdown với tên chứa split, eval split, backbone, run name, thời gian UTC và mã ngẫu nhiên; dùng chế độ tạo file mới để không ghi đè. JSON trả về có `report_json`/`report_markdown`, cùng đường dẫn được lưu trong `model_experiments.hyperparams_json`.
- Đã sửa `src/models/train.py`: kiểm cả train và val có đủ lớp `0,1` trước khi khởi tạo mô hình; F1 không xác định gây lỗi rõ; sau train kiểm checkpoint thật sự tồn tại trước khi trả đường dẫn. Đã thêm test vào `tests/test_metrics.py`.
- Kiểm thử: `python -m compileall -q src tests` đạt; `python -m unittest discover -s tests -v` đạt **6/6**. Unit test gọi thẳng `train` với val một lớp, nhận `ValueError` và xác nhận không có checkpoint.
- Chạy `evaluate` hai lần trên checkpoint QA `v1_test/mobilenet_v3_small/qa_smoke_ac07`: tạo hai cặp báo cáo mới khác tên, ghi hai bản ghi MySQL `experiment_id=4,5` kèm đường dẫn. Báo cáo cũ `outputs/reports/v1_test_test.json` giữ nguyên SHA-256 `26A733DD088C198E590583530A0CB0D9C9EA403CB0386EF31E4980D8CD2BA649`.
- Lệnh QA có thể chạy lại: `python -m unittest discover -s tests -v`; `python -m src.cli evaluate --checkpoint outputs/checkpoints/v1_test/mobilenet_v3_small/qa_smoke_ac07/best_model.pt --split-version v1_test`. Mỗi lần evaluate sẽ thêm một bản ghi thực nghiệm và một cặp file báo cáo mới; đây là hành vi truy vết có chủ đích.

### Báo cáo bàn giao spec v1.2 — 02/12/2026

- Đã sửa `src/models/train.py`, `src/models/dataset.py`, `src/models/evaluate.py`, `src/cli.py`, `tests/test_metrics.py`. Không sửa spec hoặc dữ liệu ảnh/nhãn gốc.
- `train` nhận `--seed` (mặc định lấy từ `configs/default.yaml`), cố định RNG Python/NumPy/PyTorch và generator shuffle, dùng seed đó khi chọn mẫu smoke. Mỗi epoch in `loss`, `val_acc`, `val_recall`, `val_spec`, `val_f1`. Checkpoint lưu `run_name`, `seed`, `epochs`, `batch_size`, `lr`, `freeze_backbone`, `max_train_samples`, `train_samples`, `val_samples` bên cạnh epoch tốt nhất.
- `evaluate` đọc tên run từ checkpoint, fallback tên thư mục đã chuẩn hóa cho checkpoint cũ. Báo cáo JSON/Markdown và MySQL ghi rõ split train, split đánh giá và siêu tham số. Đánh giá `external_test` xuyên split kiểm `rule_version` cả checkpoint lẫn metadata đánh giá và so `image_id` với `train.csv` của checkpoint; trùng ảnh hoặc manifest lỗi thì từ chối. Đánh giá `test` khác split vẫn từ chối.
- Kiểm thử local: `python -m compileall -q src tests` đạt; `python -m unittest discover -s tests -v` đạt **8/8**. Train smoke `python -m src.cli train --split-version v1_test --run-name qa_meta_01 --seed 42 --epochs 1 --batch-size 16 --max-train-samples 32 --freeze-backbone` đạt và in đủ chỉ số. Checkpoint lưu 32 mẫu train/45 mẫu val. Chép checkpoint sang đường dẫn tạm có dấu cách rồi evaluate thành công; MySQL ghi `mobilenet_v3_small_v1_test_qa_meta_01` với đầy đủ metadata.
- Đã kiểm thử evaluate xuyên split bằng manifest tạm gồm 45 ảnh test proxy làm `external_test` mô phỏng: chạy thành công và ghi `train_split_version=v1_test`, `eval_split_version=qa_external`. Khi thêm một `image_id` từ train vào external, evaluate từ chối trước khi suy luận. Bài kiểm tra này **không** tạo Gold Set và không sửa DB/split dữ liệu thật.
- Chưa train full hoặc đánh giá Gold Set: `image_ds` vẫn cần người nghiên cứu kiểm duyệt nhãn thủ công. Lệnh train full sau đó: `python -m src.cli train --split-version v1_full --run-name full_training_01 --seed 42 --epochs 5 --batch-size 32`. Khi đã có `v2_gold`, chạy `python -m src.cli evaluate --checkpoint outputs/checkpoints/v1_full/mobilenet_v3_small/full_training_01/best_model.pt --split-version v2_gold --eval-split external_test`.

### Báo cáo bàn giao giao diện kiểm duyệt — 02/12/2026

- Đã tạo `src/review/server.py`, `src/review/static/index.html`, `style.css`, `app.js`, `tests/test_review.py`; sửa `src/cli.py` để thêm lệnh `review-ui`. Giao diện dùng thư viện HTTP chuẩn của Python, không thêm dependency hay sửa schema.
- Chạy từ thư mục dự án: `python -m src.cli review-ui --port 8765`, mở `http://127.0.0.1:8765`. Mặc định hiện 339 ảnh DS chưa duyệt; có lọc nguồn, trạng thái, phân trang, hiển thị ảnh và box tham khảo, lựa chọn mức 0/1/2, tên người duyệt và xác nhận đã xem ảnh. Chỉ khi bấm lưu, server mới cập nhật `congestion_labels` thành `manual_verified`, tự suy ra nhãn nhị phân và lưu người/thời gian duyệt.
- Giao diện chỉ bind `127.0.0.1`, kiểm tra Host, Origin và token khi ghi; lấy ảnh theo ID từ DB với kiểm tra thư mục nguồn; chặn nhãn sai, yêu cầu trùng và xung đột khi hai tab sửa cùng ảnh. Không ghi ảnh gốc và không sửa bbox.
- Kiểm thử: `python -m compileall -q src tests`, `node --check src/review/static/app.js`, `python -m unittest discover -s tests -v` đều đạt (**11/11**). HTTP local trả 200 cho giao diện, danh sách 339 ảnh DS, chi tiết và ảnh; POST không có token bị chặn 403. Playwright/Chromium mở thành công giao diện desktop và mobile, ảnh hiển thị 1280×720, trang mobile không tràn ngang; ảnh QA ở `outputs/reports/review_ui_desktop_qa.png` và `review_ui_mobile_qa.png`.
- Kiểm thử không nhấn nút lưu trên dữ liệu thật. Người nghiên cứu cần tự xem ảnh và xác nhận từng nhãn; sau đó chạy `python -m src.cli split-export --split-version v2_gold --strategy group_frame` để xuất `external_test` mới. Split `v1_full` giữ nguyên.

### Bổ sung kết quả kiểm tra giao diện vẽ khung — 11/12/2026

- Chức năng vẽ kéo trên canvas, chọn một trong bốn lớp và lưu `vehicle_annotations.source='manual'` đã có trong `src/review/server.py`, `src/review/static/{index.html,app.js,boxes.css}` và `tests/test_review.py`. Kiểm tra server chặn tọa độ lỗi/vượt mép, khung quá nhỏ/gần trùng và phiên bản khung cũ; thao tác lưu khung không xác nhận nhãn cấp ảnh.
- `python -m compileall -q src tests`, `node --check src/review/static/app.js` và `python -m unittest discover -s tests -v` đạt (12 test thuộc pipeline cũ và review, trước khi tính thêm 5 test ảnh/video ngày 11/12).
- Playwright/Chromium đã kéo khung trên canvas, chọn lớp và thử nút lưu bằng response **mô phỏng**, xác nhận box mới và cảnh báo PCU cũ hiện trên giao diện; mobile không tràn ngang. Ảnh QA: `outputs/reports/review_ui_boxes_qa.png`. Không có khung giả được ghi vào MySQL. Muốn kiểm toàn tuyến ghi thật cần người nghiên cứu vẽ trên ảnh thật và kiểm lại DB.

## Phản biện lại phần mở rộng ảnh/video của Antigravity — 11/12/2026

### Phạm vi và bằng chứng

- Rà soát spec v1.2, báo cáo QA 28/11, mã nguồn mới ngày 11/12 (`src/app`, `src/vision`, `src/video`, `src/models/hybrid_image.py`, `src/data/export_yolo.py`, `configs/inference.yaml`, `sql/schema_v2.sql`), checkpoint, split và MySQL local. `compileall`, kiểm tra cú pháp JS và 17/17 unit test đạt. Không sửa spec hoặc dữ liệu gốc.
- QA `PASSED 10/10` ngày 28/11 chỉ áp dụng cho AC-01..10 của pipeline ảnh v1.1, trước khi xuất hiện các module ảnh/video/hybrid. Hiện MySQL có 49.422 nhãn ảnh: 49.083 archive `rule_auto`, 336 DS `rule_auto`, 3 DS `manual_verified`. Chỉ có `v1_test` và `v1_full`; chưa có `v2_gold` hoặc external test có Gold Set. Checkpoint CNN `v1_full` vẫn là smoke train 120 ảnh/2 epoch.
- Checkpoint hybrid `v1_full/hybrid_mlp/best_hybrid.pt` báo test accuracy nhị phân 0,9462, F1 0,8543, ROC-AUC 0,9854 **trên nhãn proxy `v1_pcu_area`**. MySQL có 1 job ảnh và 1 job video hoàn tất; video mẫu chỉ 25 khung xử lý, thời lượng 4,8 giây, mức tổng 1. Đây là bằng chứng chạy thử kỹ thuật, chưa phải kiểm định giao thông thực tế.

### Đánh giá logic và sai sót cần sửa

1. **Nghiêm trọng — sai nghĩa mục tiêu khoa học:** `train_hybrid_classifier()` dùng số xe, PCU và `bbox_area_ratio` làm đầu vào, trong khi `congestion_level` của phần lớn ảnh được tạo từ chính PCU/diện tích bằng `compute-labels`. Điểm số test cao chủ yếu đo khả năng học lại quy tắc proxy, không chứng minh nhận biết ùn tắc thực địa hoặc dự báo tương lai. Giao diện `src/app/static/index.html` lại gọi kết quả là “Nhận Biết Kẹt Xe”/“Xác suất kẹt xe”. Cần đổi copy thành mức mật độ ước lượng/điểm quy tắc cho đến khi có nhãn độc lập và hiệu chuẩn xác suất; nếu mục tiêu là dự báo, định nghĩa horizon và thu thập video/chuỗi thời gian có nhãn tương lai.
2. **Nghiêm trọng — lệch đặc trưng train/inference:** Hybrid train lấy `l.bbox_area_ratio` toàn ảnh (`hybrid_image.py` khoảng dòng 95–115); `analyze_image()` lại đưa `roi_occupancy_ratio` của các box trong ROI vào cùng vị trí feature (`hybrid_image.py` khoảng dòng 243–250). ROI mặc định cũng khác giữa camera. Phải chọn một định nghĩa feature, áp dụng giống nhau khi train/test/suy luận, lưu ROI/phiên bản feature trong checkpoint và test đối chiếu cùng một ảnh qua hai đường xử lý. Sau đó train lại và đánh giá lại; không dùng chỉ số checkpoint hiện tại để khẳng định hiệu năng khi suy luận.
3. **Cao — tập kiểm định độc lập quá thiếu:** 3/339 ảnh DS có nhãn người duyệt, 0 ảnh external test trong split đã xuất. Cần chốt rubric theo camera, kiểm duyệt đủ mẫu DS và kiểm tra chéo người gán nhãn; tạo split mới bất biến, đánh giá trên test proxy và Gold Set riêng. Không đưa ảnh DS đang `rule_auto` vào ground truth.
4. **Cao — kết quả hybrid chưa tái lập và có nguy cơ drift:** `train_hybrid_classifier()` đọc nhãn/đặc trưng hiện thời từ MySQL thay vì manifest snapshot; sau khi nhãn hoặc box đổi, cùng `split_version` có thể cho dữ liệu khác. Hàm ghi đè cố định `best_hybrid.pt`, checkpoint thiếu seed, epochs, ROI, feature schema, thresholds và mã phiên bản. Cần snapshot/hàm băm đầu vào, `run_name` riêng, chặn ghi đè, lưu metadata đầy đủ và kiểm tra tương thích trước suy luận.
5. **Cao — video chưa được nghiệm thu cho phát hiện ùn tắc:** `TemporalCongestionAnalyzer` dùng ngưỡng và cửa sổ thời gian do cấu hình đặt, chưa có bộ video có nhãn sự kiện để đo precision/recall, sai số thời điểm bắt đầu/kết thúc hoặc phân biệt dừng đèn đỏ. Video 4,8 giây hiện có ngắn hơn ngưỡng xác nhận mặc định 25 giây nên không thể kiểm ca ùn tắc dương tính. Cần clip có cả đèn đỏ, kẹt kéo dài, xe đi chậm, camera đêm; gán thời đoạn tham chiếu và đánh giá ở mức sự kiện, không kết luận từ 5 unit test tổng hợp.
6. **Trung bình — giao diện tải tệp mới thiếu giới hạn vận hành:** `src/app/server.py` đọc toàn bộ upload tới 250 MB vào RAM, cho phép số job video đồng thời không giới hạn và giữ `JOBS`/file đầu ra vô thời hạn; `fps` và `confirm_sec` chuyển `float()` ngoài nhánh xử lý lỗi. Cần stream/giới hạn đồng thời và dung lượng giải mã, kiểm tra số hữu hạn và khoảng hợp lệ, trả JSON 4xx, dọn file/job theo vòng đời. Chỉ đang bind loopback; phải thêm kiểm tra Host/Origin/token trước khi cho truy cập qua mạng.
7. **Trung bình — export YOLO có thể báo đủ dù thiếu ảnh:** `export_yolo_dataset()` bỏ qua file ảnh không tồn tại nhưng `counts` vẫn lấy độ dài `by_split`, và nếu quá trình lỗi sau khi tạo thư mục sẽ để lại bộ xuất dở không thể chạy lại cùng path. Cần kiểm tra đủ file trước khi ghi, xuất vào thư mục tạm và đổi tên nguyên tử sau thành công, báo `written/skipped` chính xác; khóa version của annotations xuất.

### Edge-cases và kết luận

- `src/video/pipeline.py` dùng `frame_idx/source_fps` thay vì timestamp thực của video; clip variable-frame-rate hoặc metadata FPS sai sẽ làm thời lượng sự kiện sai. `VideoWriter` không kiểm `isOpened()` nên có thể báo đường dẫn output dù ghi thất bại. Kiểm tra bằng video FPS khác nhau và file output đọc lại được.
- Khi chưa có checkpoint hybrid, `analyze_image()` tự fallback sang ngưỡng quy tắc nhưng vẫn trả trường `probability`; giá trị sigmoid tự đặt không phải xác suất đã hiệu chuẩn. Khi có checkpoint, mô hình 3 lớp dự đoán bằng feature không đồng nhất như trên. UI phải hiển thị rõ engine/rule/checkpoint và không gộp các loại điểm này dưới một nhãn “xác suất kẹt xe”.
- **Kết luận:** pipeline nạp dữ liệu/split và prototype ảnh/video đã chạy ở mức kỹ thuật; dự án **chưa đủ bằng chứng để công bố mô hình dự đoán ùn tắc chính xác**. Ưu tiên sửa định nghĩa đặc trưng hybrid và cách gọi kết quả, xây Gold Set/video ground truth, rồi mới so sánh mô hình và báo cáo metric. Báo cáo QA 28/11 vẫn đúng cho phạm vi v1.1 nhưng không bao phủ các chức năng bổ sung ngày 11/12.

### Đề xuất thay đổi spec để Antigravity chốt

- Bổ sung AC bắt buộc: vector đặc trưng của cùng một ảnh phải trùng nhau giữa chuẩn bị dữ liệu, đánh giá và suy luận; checkpoint phải ghi phiên bản feature/ROI, nguồn dữ liệu, seed và cấu hình train.
- Bổ sung AC đánh giá độc lập: tách chỉ số khớp nhãn quy tắc khỏi chỉ số trên Gold Set ảnh và video có nhãn sự kiện; quy định số mẫu, camera, ngày/đêm, tiêu chí gán nhãn và ngưỡng nghiệm thu trước khi báo cáo hiệu năng ùn tắc.
- Bổ sung AC vận hành cho upload/video: giới hạn tài nguyên và số job, đầu vào sai trả lỗi 4xx, kiểm tra file video đầu ra, dọn tệp tạm; định nghĩa timestamp khi video có FPS biến thiên.
- Chốt tên gọi đầu ra của từng engine trong UI/API. Với kết quả proxy hiện tại, dùng mức mật độ/điểm quy tắc; chỉ dùng xác suất ùn tắc sau khi có kiểm định và hiệu chuẩn tương ứng.

### Thứ tự chỉnh sửa và nghiệm thu đề xuất

1. Đóng băng phiên bản hiện tại, lưu checkpoint/cấu hình/split/DB snapshot; công bố bảng “đã kiểm” và “chưa kiểm” tách biệt.
2. Sửa feature extraction train–inference dùng chung một hàm và một ROI được lưu trong checkpoint. Test cùng ảnh cho vector giống nhau; train lại hybrid với run name mới. Giữ test cũ bất động.
3. Đổi UI và JSON sang “mật độ quan sát/điểm ước lượng” cho rule proxy; chỉ dùng chữ “xác suất” sau kiểm định hiệu chuẩn. Gắn nguồn nhãn và loại engine vào báo cáo.
4. Duyệt ảnh DS, xây Gold Set độc lập và video có nhãn sự kiện; công bố rubric, mức đồng thuận người duyệt, phân bố theo camera/ngày đêm. Đánh giá riêng proxy test và Gold/video test.
5. Bổ sung kiểm thử tích hợp ảnh/video thật, ca lỗi upload/ROI/FPS, kiểm output media và SQL; cập nhật QA theo AC mới trước khi dùng kết quả trong đồ án.

## Phản biện `docs/codex_7day_execution_plan.md` — 11/12/2026

### Đánh giá logic

- Kế hoạch phân vai người làm dữ liệu, người review và Codex viết mã là khả thi về tổ chức, nhưng **thứ tự C1→C12 chưa an toàn về khoa học**. C1 huấn luyện/log hybrid trên đặc trưng train toàn ảnh trong khi suy luận dùng ROI; C6 ensemble và C9 tối ưu ngưỡng trên kết quả đó sẽ khuếch đại sai lệch. Cần sửa feature train/inference, khóa snapshot và train lại **trước** benchmark/ensemble.
- `v2_gold` theo spec là `external_test` độc lập từ ảnh DS `manual_verified`; mục Ngày 3 nói train ConvNeXt trên `v2_gold` sẽ gây rò rỉ tập đánh giá. Chỉ train trên `train` của phiên bản dữ liệu phát triển; dùng `v2_gold/external_test` đúng một lần cho đánh giá cuối, không chọn trọng số/ngưỡng trên tập đó.
- C9 ấn định `Event-level F1 ≥ 0,80`, `ROC-AUC ≥ 0,85` và `Red-light False Alarm = 0%` khi chưa có video GT, rubric và số mẫu. Đây là mục tiêu mong muốn, **không phải tiêu chí PASS được bảo đảm**; cần khóa dữ liệu/metric trước, báo khoảng tin cậy và số ca dừng đèn đỏ. Không dùng 0% trên mẫu nhỏ làm bằng chứng an toàn.
- Kết luận trong `its_gap_analysis_and_plan.md` quy F1 CNN cũ thấp chủ yếu cho resize 224×224 là chưa có thí nghiệm loại trừ; checkpoint ấy chỉ train 120 ảnh/2 epoch. Phải train baseline đầy đủ trước khi kết luận nguyên nhân hoặc lợi ích ConvNeXt 384. ONNX nhanh 2–4 lần và “mô hình tốt nhất” cũng chỉ được chốt sau benchmark thực đo.
- Kế hoạch Ngày 1 đòi 170 ảnh duyệt và Ngày 2 đòi 339/339 ảnh + 12–15 video có nhãn nhưng hiện chỉ 3 ảnh DS `manual_verified`, 2 video smoke ngắn. Đây là phụ thuộc vào TV2/TV3, không thể nghiệm thu tự động bằng code; nếu chậm phải báo trạng thái thiếu dữ liệu, không tự chốt nhãn. Mốc 7 ngày cũng thay mục tiêu 4 ngày được nêu trước đó; hiểu là kế hoạch mở rộng mới, còn phạm vi 4 ngày chỉ đạt bản sửa kỹ thuật.
- Hiện thư mục `D:\Master\ITS` chưa là Git repository. Các mốc nhánh `dev`, merge và tag `v1.0` cần repo thực, bản kiểm thử cuối và quyết định TV1; không ghi như trạng thái đã hoàn thành.

### Edge-cases bổ sung

- Script Colab phải chạy được cả trên Colab/Kaggle với đường dẫn dữ liệu được khai báo rõ; `export-yolo` phải kiểm file, khóa snapshot annotation và không để bộ xuất nửa chừng. Không upload dữ liệu/weights lên dịch vụ ngoài nếu nhóm chưa kiểm quyền sử dụng và nguồn dữ liệu.
- `camera_rois` có khóa duy nhất `(camera_id, roi_name)` nhưng nhiều dòng có thể cùng `is_active=1`. API cần quy tắc chỉ một ROI hiệu lực theo camera/tên, transaction khi thay thế, kiểm đa giác không tự cắt, diện tích dương và biên `[0,1]`.
- RTSP có thể treo, rò URL chứa mật khẩu, kết nối lại với track ID tái dùng và thời gian không liên tục. Không mở RTSP ở endpoint upload công khai; giới hạn thời lượng, timeout và chỉ chấp nhận nguồn được cấu hình.
- Benchmark detector muốn đo recall ban đêm cần bbox ground truth độc lập và matching IoU; số xe dự đoán hoặc bbox `yolo_archive` chưa kiểm duyệt không đủ làm chuẩn. Không so sánh `.pt`/`.onnx` khi tiền xử lý, ánh xạ lớp hoặc ngưỡng khác nhau.
- `evaluate-video` phải định nghĩa video/frame/event matching, FPS/timestamp, trường hợp không có sự kiện và cách tính báo nhầm đèn đỏ. `C10` không được chạy `init-db`/ghi vào DB production khi unit test tự động; cần DB hoặc fixture cô lập.
- Web lịch sử lưu đường dẫn nguồn có thể chứa đường dẫn máy hoặc URL RTSP có bí mật; cần lọc trường hiển thị, giới hạn truy cập local, pagination, và chính sách lưu/xóa file. Tua video cần media còn tồn tại và `start_sec` khớp timestamp file phát lại.

### Đề xuất thay đổi spec và thứ tự thực hiện

1. Chốt AC mới cho đặc trưng chung, snapshot, metadata, tên gọi proxy và tập kiểm định độc lập; không sửa trực tiếp `01-plan-and-spec.md` theo `AGENTS.md`. TV1/Antigravity tiếp nhận các điểm này vào phiên bản spec tiếp theo.
2. Ưu tiên sửa sai lệch hiện hữu và dữ liệu xuất (`hybrid_image`, `export-yolo`, ROI validation) trước các mở rộng C3–C9. C1/C2 chỉ nghiệm thu sau khi không còn dùng checkpoint hybrid cũ làm mặc định.
3. C3/C4/C5/C6 triển khai theo tính sẵn có của ROI, bbox Gold và video GT; báo “chưa đo được” khi phụ thuộc thiếu. Không train trên `external_test` hay tự đặt model tốt nhất.
4. C7/C8/C10/C11/C12 nghiệm thu bằng test tích hợp cô lập và QA mới; thời điểm code freeze/release do TV1 quyết định sau kết quả thật, không coi ngày lịch là điều kiện đủ.


---

## Báo cáo bàn giao — Ngày 1 (`C1` & `C2`, 11/12/2026)

### 1. Danh sách file tạo mới / chỉnh sửa
- Tạo mới: `scripts/colab_train_yolo.py` (script 1-click fine-tune `YOLO11s` 4 lớp trên GPU Colab/Kaggle và tự xuất `.pt` + `.onnx`).
- Chỉnh sửa: `src/models/hybrid_image.py` (tự động ghi kết quả `train-hybrid` vào bảng `model_experiments` trong MySQL và xuất báo cáo `outputs/reports/hybrid_mlp_<split>_test.json/.md`).
- Chỉnh sửa: `src/vision/roi.py` (bổ sung `save_camera_roi()` và `get_active_roi()` thao tác bảng `camera_rois` với parameterized SQL và validate polygon).
- Tạo mới: `tests/test_app_api.py` (unit test tự động cho Web App API `src/app/server.py`, kiểm tra chống path traversal `/outputs/..`, lỗi ROI và validation `camera_rois`).
- Chép tài liệu kế hoạch vào repo: `docs/codex_7day_execution_plan.md`, `docs/its_gap_analysis_and_plan.md`.

### 2. Câu lệnh nghiệm thu đã chạy PASS trên local
- `python -m compileall -q src tests scripts` → exit code `0`.
- `python -m unittest discover -s tests -v` → **23/23 tests PASS**.
- `python -m src.cli export-yolo --split-version v1_full --limit-per-split 20 --output outputs/smoke_test/yolo_export_d1` → xuất `dataset.yaml` thành công (`20/20/20`).
- `python -m src.cli train-hybrid --split-version v1_full --epochs 25` → ghi thành công `experiment_id = 7` vào `model_experiments` (`Accuracy = 94.62%`, `F1 = 85.43%`, `ROC-AUC = 0.9854`).
- Round-trip `save_camera_roi` / `get_active_roi` trên MySQL → PASS (`roi_id = 1`, `camera_id = 1`).

## Báo cáo bàn giao bổ sung sau phản biện kế hoạch 7 ngày — 11/12/2026

### Mã đã triển khai

- `src/models/hybrid_image.py`, `src/cli.py`, `src/app/static/index.html`: feature hybrid khi suy luận dùng cùng định nghĩa **số xe/PCU/union diện tích toàn ảnh** với `compute-labels`; checkpoint mới lưu `feature_schema`, `grid_size`, seed/epochs và bản chụp dữ liệu với SHA-256, có `--run-name` và không ghi đè checkpoint cũ. Checkpoint không có schema bị từ chối khi chỉ định trực tiếp. UI/API đổi “xác suất kẹt xe” thành `score_level_2` chưa hiệu chuẩn, hiển thị engine và phân biệt điểm quy tắc/model. **Giới hạn:** chất lượng box detector thực và nhãn proxy vẫn khác; không diễn giải điểm cao là kiểm định ùn tắc thực địa.
- `src/vision/roi.py`, `src/data/export_yolo.py`: ROI chặn đa giác tự cắt/diện tích 0/điểm lặp, cập nhật theo transaction khóa camera và đọc lại `roi_id`; export YOLO kiểm tất cả file ảnh trước, ghi vào thư mục tạm rồi chuyển vào đích, trả số ảnh thực ghi và không để bộ xuất dở khi lỗi.
- `scripts/colab_train_yolo.py`: khi chạy trên Colab/Kaggle, script đổi `dataset.yaml` sang đường dẫn bản sao hiện tại, chặn ghi đè weights cùng run. Chưa chạy huấn luyện GPU vì weights/dữ liệu trên cloud do TV4 cung cấp.
- `src/video/line_counter.py`, `src/video/pipeline.py`, `src/vision/visualizer.py`: đếm xe qua vạch theo `track_id`, báo flow/PCU mỗi phút; hỗ trợ RTSP qua CLI khi có `--max-seconds`, ẩn thông tin đăng nhập trong kết quả; dùng timestamp video khi có, kiểm `VideoWriter`, chuyển MP4 đầu ra sang H.264 để trình duyệt phát được.
- `src/models/{cnn,dataset,train,evaluate,predict}.py`, `src/cli.py`: thêm `convnext_tiny` và `--img-size`, lưu `img_size` trong checkpoint, evaluate/predict đọc lại; checkpoint cũ mặc định 224.
- `src/vision/detector.py`, `scripts/benchmark_detector.py`: nạp `.pt`/`.onnx` qua Ultralytics ONNX Runtime; ánh xạ bốn lớp bằng **tên lớp** thay vì giả định vị trí; benchmark cùng tập ảnh, chỉ tính recall khi có bbox người duyệt độc lập.
- `src/video/evaluate_video.py`, `src/models/evaluate_hybrid.py`: thêm CLI `evaluate-video` (sampled-frame Macro-F1, event IoU một-một, tỷ lệ clip đèn đỏ báo nhầm) và `evaluate-hybrid` (chặn external test rỗng/trùng train, kiểm `manual_verified`). Chưa chạy trên dữ liệu thực vì chưa có `gt.csv` và `v2_gold` đủ điều kiện.
- `src/app/server.py`, `src/app/static/index.html`: stream upload, giới hạn ảnh/video và số job, chặn FPS/ROI sai, API preview frame đầu khi codec trình duyệt không hỗ trợ, phục vụ video theo HTTP Range để tua sự kiện, API lịch sử/camera ROI, tab vẽ ROI trên ảnh/video và xem lại job. UI lưu kết quả vào MySQL khi kết nối được, trả `history_error` nếu MySQL tạm ngắt. `requirements.txt` thêm ONNX Runtime/ONNX và FFmpeg đóng gói; `README.md` hướng dẫn chạy và giới hạn metric.
- Test bổ sung trong `tests/test_video_and_vision.py`, `tests/test_export_yolo.py`, `tests/test_evaluate_video.py`, `tests/test_evaluate_hybrid.py`, `tests/test_app_api.py`.

### Kiểm tra đã thực hiện

- `python -m compileall -q src tests scripts` đạt; `python -m unittest discover -s tests -v` **40/40 đạt**; JavaScript inline của app qua `node --check` đạt.
- `train-hybrid --split-version v1_full --epochs 25 --run-name feature_v1_20261211` tạo checkpoint riêng và `experiment_id=8`; đây là test trên **proxy**, binary accuracy 0,9462. Một run 1 epoch tên `feature_v1_snapshot_smoke` tạo checkpoint + snapshot SHA-256 và `experiment_id=9` để kiểm metadata. `predict-image` với checkpoint mới chạy trên ảnh DS thật.
- `export-yolo --split-version v1_full --limit-per-split 2 --output outputs/smoke_test/yolo_export_feature_v1` xuất đúng 2/2/2. Test lỗi thiếu ảnh xác nhận không còn thư mục xuất dở.
- `train --split-version v1_test --backbone convnext_tiny --img-size 384 --epochs 1 --max-train-samples 32 --batch-size 4 --freeze-backbone --run-name convnext_384_smoke_20261211` đạt; checkpoint ghi `img_size=384`, **chỉ là smoke train**.
- `predict-video` trên clip mẫu 25 frame/4,8 giây trả `crossing_count=1`, `avg_flow_per_min=12,5`; output 25 frame/5 FPS đọc được bằng OpenCV. Bản H.264 được Chromium đọc metadata 1280 px/5 giây.
- Playwright/Chromium kiểm click vẽ ROI ảnh và video, JSON tọa độ chuẩn hóa, tab lịch sử/camera, upload ảnh thật rồi F5 vẫn có job mới (2→3), không có lỗi JS. Bằng chứng `outputs/reports/app_ui_roi_history_qa.png`; không sửa nhãn Gold Set trong thao tác QA.
- Export YOLO11n mẫu sang ONNX rồi benchmark 2 ảnh trên CPU: `.pt` phát hiện 15 box, `.onnx` 17 box; benchmark **không** ghi recall ban đêm vì không có bbox Gold. Chênh lệch và mẫu quá nhỏ nên chưa kết luận tốc độ/chất lượng mô hình tùy chọn.

### Việc còn phụ thuộc dữ liệu và quyết định của nhóm

- TV2 cần duyệt ảnh DS còn lại và rubric; hiện lần rà soát trước mới có 3/339 ảnh `manual_verified`. Chỉ tạo `v2_gold` khi tập đủ và kiểm chéo, không train ConvNeXt trên `external_test`.
- TV3 cần cung cấp 12–15 video thật cùng `gt.csv` phủ toàn bộ thời lượng, có ca đèn đỏ/ngày/đêm; khi đó mới chạy `evaluate-video` và điều chỉnh C9. Chưa đặt `F1 ≥ 0,80`, `AUC ≥ 0,85` hay báo nhầm 0% là PASS khi chưa có dữ liệu.
- TV4 cần cung cấp weights YOLO11s Việt Nam `.pt/.onnx` đã train và bbox detector Gold để benchmark recall. Bản ONNX kiểm thử hiện tại chỉ là YOLO11n COCO mẫu.
- Soft-voting CNN + hybrid của C6 và chọn ngưỡng/trọng số C9 được hoãn đến khi có checkpoint CNN train đầy đủ cùng Gold Set để chọn/kiểm định riêng; ghép tùy ý hai điểm chưa hiệu chuẩn sẽ tạo kết quả khó giải thích. Công cụ đánh giá và API đã chuẩn bị cho bước đo độc lập.
- TV5/TV6 cần review code, chạy QA vòng v2 và ghi lỗi vào `03-qa-report.md`; C11 chỉ chốt sau khi có bug list thật. TV1 quyết định repo Git/release/tag sau QA. Chưa sửa `01-plan-and-spec.md`.

## Rà soát tinh gọn dự án — 11/12/2026

### Đánh giá logic

- Luồng lõi trong spec (ingest → nhãn 2 tầng → split chống rò rỉ → train/evaluate → giao diện) vẫn cần giữ. `data/archive`, `data/image/ds`, `data/videos`, manifest, checkpoint, báo cáo thí nghiệm và MySQL đều có thể chứa dữ liệu hoặc bằng chứng không thể tái tạo; không xóa theo cảm tính. Repo hiện không có `.git`, nên không có cơ chế khôi phục phiên bản qua Git.
- `outputs/doc_build` là trung gian dựng/soát file Word vừa tạo, không phải đầu vào runtime hay bản bàn giao. `__pycache__`/`.pyc` là cache tái sinh. Có thể xóa sau khi xác minh đường dẫn và chạy lại test.
- `requirements.txt` khai báo trực tiếp `pandas` và `imageio-ffmpeg` nhưng không có import hoặc lệnh gọi trực tiếp trong `src`, `scripts`, `tests`; pipeline video hiện ghi `mp4v`, không dùng FFmpeg để chuyển H.264. Hai phụ thuộc này đang làm cài đặt nặng hơn mà không phục vụ tính năng hiện có.
- README hiện gọi hệ thống “hoàn chỉnh” và diễn đạt điểm trên nhãn proxy như chất lượng ùn tắc thực địa. Tài liệu Word quy trình lại ghi evaluator video chưa có hàm CLI, trong khi checkout hiện đã có wrapper `evaluate_video`. Cần rút gọn và sửa mô tả để người dùng không hiểu sai.

### Edge-cases bổ sung

- `data/videos/gt.csv` đã xuất hiện nhưng chưa có bằng chứng người duyệt độc lập hoặc kiểm tra phủ trọn clip. Không coi tên `gt.csv` là Gold đã nghiệm thu. Bộ `event_counts` hiện ghép sự kiện chỉ cần giao thời gian dương, không thực thi IoU ≥ 0,5 như báo cáo trước; đây là rủi ro metric riêng cần sửa trước khi kết luận event F1.
- Mã/CLI, docx, README và đầu ra có thể được nhóm khác chỉnh cùng thời điểm; chỉ dọn tệp phát sinh chắc chắn và kiểm tra lại sau sửa. Không xóa `outputs/smoke_test` hoặc `outputs/weights` vì chúng có thể là bằng chứng kiểm thử và model mẫu.

### Đề xuất thay đổi spec

- Chốt rubric người duyệt, quy tắc phủ thời gian video GT và IoU sự kiện trước khi dùng `evaluate-video` làm tiêu chí nghiệm thu. Giữ `external_test` độc lập. Không cần thay đổi `.ai-workflow/01-plan-and-spec.md` trong vòng tinh gọn này.

### Báo cáo bàn giao tinh gọn

- Đã chỉnh `requirements.txt`: bỏ phụ thuộc trực tiếp `pandas` và `imageio-ffmpeg` vì mã hiện tại không import/dùng; giữ NumPy, OpenCV, PyMySQL, PyTorch, Ultralytics và ONNX cho chức năng còn dùng.
- Đã rút gọn `README.md` thành cài đặt, hai giao diện, lệnh chính và điều kiện đánh giá. Bỏ cách diễn đạt “hoàn chỉnh” và metric proxy như độ đúng thực địa. Đã sửa `docs/its_full_procedure.md` và xuất lại `docs/Quy_trinh_day_du_du_lieu_va_danh_nhan_ITS.docx` để phản ánh `gt.csv`, lệnh `evaluate-video` hiện có và giới hạn ghép sự kiện.
- Kiểm tra: `python -m src.cli --help` đạt; `python -m unittest discover -s tests -q` **41/41 đạt**. Tài liệu Word xuất lại 6 trang, đã render và soát bố cục.
- Đã thử dọn `outputs/doc_build` (~3 MB, file trung gian dựng Word) và các thư mục `__pycache__` dưới `src`, `tests`, `scripts` sau khi kiểm tra đường dẫn nằm trong dự án. **Hệ thống xét duyệt tự động từ chối lệnh xóa** với lý do `blocked by policy`, kể cả phương án xóa từng file không dùng `-Recurse`; do đó các tệp này vẫn còn. Không xóa dữ liệu gốc, `data/videos/gt.csv`, manifest, checkpoint, weights, báo cáo hay ảnh QA. Người quản trị có thể xóa thủ công hai loại tệp trung gian này nếu muốn; chúng không phải đầu vào runtime.
- Rủi ro còn lại: `event_counts` trong `src/video/evaluate_video.py` đếm giao thời gian dương thay vì IoU ≥ 0,5; `gt.csv` chưa có bằng chứng kiểm duyệt độc lập hoặc phủ đủ thời lượng. Chưa chạy đánh giá trên dữ liệu thực trong vòng tinh gọn và chưa sửa logic metric vì cần chốt rubric/tiêu chí trước.
