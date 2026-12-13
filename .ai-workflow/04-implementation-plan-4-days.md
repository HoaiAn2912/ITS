# Kế hoạch chỉnh sửa ITS trong 4 ngày làm việc

**Lập ngày:** 11/12/2026  
**Căn cứ:** `01-plan-and-spec.md` v1.2, `02-codex-review.md` (phản biện 11/12), `03-qa-report.md` (QA phạm vi v1.1).  
**Phạm vi:** Sửa các sai lệch ảnh/hybrid, độ tin cậy thực nghiệm, xử lý upload/video và QA cho chức năng mới. Không sửa dữ liệu ảnh/nhãn gốc hoặc ghi đè split/checkpoint đã công bố. Mỗi ngày tính khoảng 8 giờ phát triển; kiểm duyệt thủ công có thể tiến hành song song.

## Mục tiêu sau 4 ngày

1. Cùng một ảnh tạo cùng vector đặc trưng trong train, evaluate và inference; mô hình hybrid mới có dữ liệu và cấu hình truy vết được.
2. UI/API gọi đúng kết quả là mức mật độ quan sát hoặc điểm quy tắc; không trình bày proxy chưa hiệu chuẩn như xác suất ùn tắc thực tế.
3. Upload, xuất YOLO và xử lý video có giới hạn tài nguyên, lỗi có thông báo rõ, không để kết quả dở được coi là thành công.
4. Có bộ test tích hợp và báo cáo QA riêng cho phạm vi mới. Chỉ công bố chỉ số kiểm định ùn tắc thực tế nếu đã có Gold Set ảnh/video đủ điều kiện.

## Ngày 1 — Chốt định nghĩa và sửa đường đặc trưng ảnh (8 giờ)

| Bước | Công việc | Đầu ra và điều kiện đạt |
| --- | --- | --- |
| 1 (1 giờ) | Lưu bản kê phiên bản hiện tại: checksum checkpoint, cấu hình, manifest split, schema và số bản ghi; chốt rubric nhãn ảnh và ROI theo camera. | Bản kê trong `outputs/reports/`; không chạm split `v1_full`. Rubric sẵn để người nghiên cứu bắt đầu duyệt 336 ảnh DS còn lại. |
| 2 (4 giờ) | Tách một hàm dựng feature dùng chung; xác định rõ diện tích toàn ảnh hay occupancy trong ROI, cách tính PCU và thứ tự feature. Chọn cùng định nghĩa cho train/evaluate/inference. | Vector và tên feature được lưu kèm phiên bản; cùng ảnh/box/ROI cho vector bằng nhau qua các đường gọi. |
| 3 (2 giờ) | Sửa `src/models/hybrid_image.py`, cấu hình ROI và test sai lệch train/inference; chặn checkpoint thiếu/khác phiên bản feature. | Test ảnh thật và ảnh tổng hợp đạt; checkpoint cũ được nhận diện là không tương thích, không dùng ngầm. |
| 4 (1 giờ) | Đổi nhãn UI/API và tài liệu kết quả thành proxy/điểm ước lượng; hiển thị engine và nguồn checkpoint/quy tắc. | Không còn thông điệp “xác suất kẹt xe” cho điểm sigmoid quy tắc hoặc mô hình chưa hiệu chuẩn. |

**Cổng cuối ngày:** feature thống nhất được chứng minh bằng test; giao diện không diễn giải sai metric.

## Ngày 2 — Tái lập thí nghiệm và dữ liệu xuất (8 giờ)

| Bước | Công việc | Đầu ra và điều kiện đạt |
| --- | --- | --- |
| 1 (3 giờ) | Sửa `train-hybrid` dùng snapshot/manifest có hash cho nhãn, box, ROI và feature; lưu `seed`, epochs, thresholds, `run_name`, dữ liệu đầu vào vào checkpoint và báo cáo. | Cùng snapshot + seed có thể truy vết; thay nhãn/box bị phát hiện; run khác không ghi đè checkpoint cũ. |
| 2 (2 giờ) | Sửa `export-yolo`: kiểm file đầu vào trước, xuất tạm rồi chuyển vào đích sau khi hoàn tất, đếm đúng file đã ghi; ghi phiên bản annotation. | Thiếu ảnh/lỗi giữa chừng trả thất bại rõ, không để bộ xuất dở ở đường dẫn chính. |
| 3 (2 giờ) | Train hybrid phiên bản mới với tên run riêng trên split proxy đã khóa; evaluate riêng 3 lớp và nhị phân, đối chiếu với checkpoint cũ nhưng ghi rõ hạn chế proxy. | Checkpoint/báo cáo mới, có metadata và confusion matrix; không dùng metric này để tuyên bố nhận biết ùn tắc thực tế. |
| 4 (1 giờ) | Kiểm thử âm tính checkpoint sai schema, snapshot thay đổi, export thiếu ảnh. | Test tái hiện được lỗi và thông điệp từ chối rõ. |

**Cổng cuối ngày:** có run hybrid mới tái lập được; dữ liệu xuất không báo thành công giả.

## Ngày 3 — Ổn định ứng dụng và video (8 giờ)

| Bước | Công việc | Đầu ra và điều kiện đạt |
| --- | --- | --- |
| 1 (3 giờ) | Giới hạn dung lượng upload, số job đồng thời và tài nguyên giải mã; validate `fps`, `confirm_sec`, ROI và kiểu file; trả 4xx có cấu trúc. | Input sai không làm đứt request; job vượt giới hạn bị từ chối; có chính sách dọn file/job. |
| 2 (3 giờ) | Dùng timestamp video khi có, xử lý FPS sai/không có; kiểm `VideoWriter.isOpened()` và đọc lại output; giữ thời lượng sự kiện theo thời gian thực. | Clip FPS khác nhau cho thời gian nhất quán; output ghi lỗi không báo thành công. |
| 3 (2 giờ) | Test tích hợp CLI/UI với ảnh thực và video mẫu, gồm đường thành công, video ngắn, file hỏng và ngưỡng xác nhận. | Báo cáo kỹ thuật cho image/video, có dấu vết job và kết quả DB/JSON/output media. |

**Cổng cuối ngày:** chức năng ảnh/video ổn định ở mức ứng dụng local. Hai video smoke hiện có chỉ xác minh luồng chạy, không đủ để chấm độ đúng của phát hiện ùn tắc.

## Ngày 4 — Gold Set, nghiệm thu và bàn giao (8 giờ)

| Bước | Công việc | Đầu ra và điều kiện đạt |
| --- | --- | --- |
| 1 (2 giờ) | Kiểm tra nhãn ảnh do người nghiên cứu đã duyệt; kiểm chéo một mẫu, ghi người duyệt/rubric và tạo split `v2_gold` mới nếu dữ liệu đủ. | `external_test` chỉ chứa `manual_verified`; không trùng train; số mẫu và phân bố được công bố. Không tự động xác nhận nhãn YOLO. |
| 2 (2 giờ) | Nếu có video thực được gán thời đoạn: chạy đánh giá sự kiện gồm precision/recall và sai số bắt đầu/kết thúc, tách ca đèn đỏ, đêm, xe chậm. | Báo cáo video có số clip, tổng thời lượng, camera và metric. Nếu thiếu video có nhãn, ghi trạng thái “chưa kiểm định thực địa”. |
| 3 (2 giờ) | Chạy lại unit/integration, kiểm tra thao tác vẽ khung và ảnh/video trên desktop/mobile; kiểm dữ liệu gốc, checkpoint cũ, split cũ còn nguyên. | QA mới có test case/AC, kết quả thực tế, lỗi còn lại và bằng chứng. |
| 4 (2 giờ) | Cập nhật `02-codex-review.md` và `03-qa-report.md`, ghi lệnh chạy, checkpoint, giới hạn kết luận và việc còn lại. | Bàn giao đủ source, test, artifact, hướng dẫn tái lập và quyết định nghiệm thu. |

**Cổng cuối ngày:** bản sửa kỹ thuật được nghiệm thu. Chỉ đánh dấu nghiệm thu khoa học khi Gold Set ảnh và video có nhãn độc lập đạt quy mô/rubric đã chốt.

## Việc cần chuẩn bị ngay và điều kiện phụ thuộc

- **Người nghiên cứu:** duyệt 336 ảnh DS còn lại qua `review-ui`; nhãn cấp ảnh và khung xe là hai thao tác riêng. Chọn mẫu kiểm chéo và ghi tiêu chí phân biệt đông xe, dừng đèn đỏ và ùn tắc.
- **Dữ liệu video:** cung cấp clip thật với camera, thời điểm, sự kiện bắt đầu/kết thúc, gồm cả ca không ùn tắc. Hiện chỉ có hai file smoke trong `outputs/smoke_test`; không đặt ngưỡng KPI video dựa trên chúng.
- **Tài nguyên:** dự trù thời gian CPU cho train/evaluate hybrid và suy luận video. Huấn luyện CNN đủ 22.647 ảnh là nhánh thực nghiệm riêng; không lấy checkpoint smoke 120 ảnh làm mốc nghiệm thu.
- **Quy tắc tiến độ:** nếu nhãn/video chưa sẵn vào ngày 4, vẫn bàn giao code và QA kỹ thuật đúng hạn, đồng thời ghi rõ phần kiểm định độc lập chưa hoàn thành. Không thay số liệu còn thiếu bằng nhãn tự động.

## Tiêu chí hoàn thành chung

- Test feature train/inference trùng nhau; checkpoint có version và nguồn dữ liệu; run mới không ghi đè run cũ.
- UI/API phân biệt proxy, model và điểm chưa hiệu chuẩn; báo cáo tách test quy tắc và Gold Set.
- Upload/video/export có kiểm tra lỗi, giới hạn tài nguyên, output hoàn chỉnh và test tích hợp.
- QA cập nhật cho chức năng mới, nêu rõ số mẫu thực tế và giới hạn của mọi chỉ số.
