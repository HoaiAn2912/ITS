# Báo cáo môn học về khai thác dữ liệu giao thông và nhận biết mật độ qua ảnh video

**Học phần:** Khai thác dữ liệu và Trí tuệ nhân tạo nâng cao  
**Đề tài:** Hệ thống giao thông thông minh ITS phân tích phương tiện từ ảnh camera và video  
**Đơn vị thực hiện:** Nhóm dự án ITS  
**Thời điểm tổng hợp:** Tháng 12 năm 2026

---

## Tóm tắt

Báo cáo trình bày một quy trình dữ liệu và hệ thống thử nghiệm trên máy local để phân tích phương tiện giao thông hỗn hợp tại Việt Nam. Dự án nạp 49.609 ảnh từ các nguồn ngày, đêm và camera thực địa; chuẩn hóa bốn lớp xe, kiểm tra chất lượng, chống trùng khung hình và lưu nhãn trong MySQL. Từ số xe, trọng số quy đổi xe con và diện tích hợp các khung xe, hệ thống tạo nhãn **proxy mật độ** cho 49.422 ảnh hợp lệ. Các nhãn này hỗ trợ huấn luyện và kiểm tra kỹ thuật, nhưng không phải quan sát độc lập về ùn tắc thực địa.

Trên tập kiểm tra `v1_full` gồm 4.851 ảnh, mô hình MLP dùng đặc trưng đã lưu đạt F1 nhị phân 0,8543 và ROC AUC 0,9854 đối với nhãn proxy; kết quả MobileNetV3 cũ lần lượt là 0,2782 và 0,5511. Hai thực nghiệm chưa có căn cứ để quy toàn bộ chênh lệch cho kiến trúc mô hình vì lịch sử huấn luyện của checkpoint CNN cũ không đủ metadata và đặc trưng MLP được trích từ nhãn đối tượng đã lưu. Pipeline video có phát hiện, theo vết và làm mượt theo thời gian, song chưa có đánh giá được xác nhận trên bộ video Gold đầy đủ. Kết luận của học phần là hệ thống dữ liệu và phần mềm đã hình thành; độ đúng của nhận biết ùn tắc thực địa vẫn cần kiểm định độc lập.

**Từ khóa:** ITS; phát hiện phương tiện; nhãn proxy; PCU; YOLO; theo vết đa đối tượng; chống rò rỉ dữ liệu.

## 1. Giới thiệu

### 1.1 Bối cảnh và bài toán

Luồng giao thông đô thị Việt Nam gồm nhiều xe máy xen kẽ ô tô, xe buýt và xe tải. Camera cố định có thay đổi lớn về ánh sáng, góc nhìn và mật độ; ảnh từ drone lại có vật thể nhỏ và chuyển động camera. Bài toán trong báo cáo là xây dựng đường đi có thể tái lập từ dữ liệu ảnh/video thô đến chỉ số phương tiện, nhãn mật độ và kết quả suy luận. Hệ thống xử lý ảnh tĩnh và video bằng hai nhánh khác nhau vì ảnh đơn không cho biết tốc độ hoặc thời gian dừng.

### 1.2 Mục tiêu và câu hỏi nghiên cứu

Nghiên cứu đặt bốn mục tiêu: (1) chuẩn hóa dữ liệu nhiều nguồn thành bốn lớp xe; (2) loại ảnh lỗi và chia tập theo khung hình/camera để hạn chế rò rỉ; (3) so sánh phân loại ảnh trực tiếp với mô hình dùng đặc trưng phương tiện; (4) xây dựng pipeline video có theo vết, chỉ số chuyển động và xem kết quả trên giao diện local. Câu hỏi kiểm định quan trọng là liệu các chỉ số trên nhãn proxy có chuyển thành khả năng nhận biết ùn tắc thực tế hay không. Dữ liệu hiện có chưa đủ để trả lời dứt điểm câu hỏi này.

### 1.3 Phạm vi và phương pháp báo cáo

Các số liệu EDA lấy từ bản chụp truy vấn MySQL `docs/report/report_stats.json`; chỉ số mô hình lấy từ báo cáo JSON của từng checkpoint. Quy mô được ghi theo **checkout local**, không đồng nhất với quy mô công bố của bộ dữ liệu nguồn. Báo cáo phân biệt kết quả đã chạy, suy luận của nhóm và công việc còn chờ người gắn nhãn. Không sử dụng tập ảnh DS chưa duyệt để công bố hiệu năng ngoài miền dữ liệu huấn luyện.

## 2. Nguồn dữ liệu và quản trị

### 2.1 Tập ảnh và video tại dự án

| Nguồn local | Quy mô | Vai trò và lưu ý |
| --- | ---: | --- |
| Archive ban ngày | 15.396 ảnh hợp lệ | Ảnh CCTV có tệp YOLO, lớp gốc 0–3. |
| Archive ban đêm | 33.874 tệp; 33.687 hợp lệ, 16 mờ, 171 trùng | Nhiều bản augment `.rf.`, lớp gốc 4–7; 16.956 frame đại diện hợp lệ. |
| Ảnh DS thực địa | 339 ảnh hợp lệ | Ảnh nhiều độ phân giải; có box tự gợi ý, mới 3 nhãn cấp ảnh `manual_verified` tại bản chụp thống kê. |
| Video local | 11 clip trong `data/videos` | Sáu clip train, bốn clip test và một clip drone; nhãn thời gian `gt.csv` hiện có năm dòng thử nghiệm, chưa xác nhận Gold. |

Trang AIHub của cuộc thi SoICT Hackathon 2024 mô tả tập phát hiện phương tiện và bài toán trong điều kiện ngày/đêm khó [1]. Số lượng ảnh trong dự án lớn hơn quy mô gốc mà trang cuộc thi công bố, do các bản augment và cách tập hợp tệp local; cần truy vết file gốc và quyền sử dụng khi công bố dữ liệu. Nguồn UIT ADrone [2] được dùng để xem xét sự khác biệt miền giữa camera CCTV và góc nhìn trên cao. Video local chỉ là phần trích sử dụng trong dự án, không phải toàn bộ bộ UIT ADrone.

![Hình 1 Phân bố nguồn dữ liệu và kiểm tra chất lượng](figures/fig1_data_sources.png)

### 2.2 Lưu trữ và khả năng tái lập

Ảnh/video gốc nằm trên hệ thống tệp. MySQL gồm 10 bảng cho camera, metadata ảnh, từ điển lớp xe, khung xe, nhãn cấp ảnh, phiên bản chia tập, thực nghiệm mô hình, ROI camera, job suy luận và sự kiện video. Cách lưu này tránh đưa ảnh lớn vào BLOB, đồng thời gắn nhãn, nguồn, người duyệt và split với ID bền vững. Các manifest CSV và checkpoint sinh ra ở `data/processed` và `outputs`; mỗi thí nghiệm cần lưu `split_version`, `rule_version`, seed, checkpoint và bản chụp cấu hình.

## 3. Làm sạch, chuẩn hóa và chia tập

### 3.1 Kiểm tra chất lượng ảnh

Quá trình `ingest` đọc kích thước, SHA 256, độ sáng trung bình và phương sai Laplacian để đánh dấu ảnh hỏng, mờ hoặc trùng nội dung. Theo bản chụp thống kê, trong 49.609 ảnh có 49.422 ảnh hợp lệ; 187 ảnh bị loại khỏi luồng huấn luyện, gồm 16 ảnh mờ và 171 bản trùng. Ngưỡng lọc nằm trong `configs/default.yaml`; các ngưỡng là quyết định kỹ thuật của dự án, cần xem lại nếu thay camera hoặc nguồn ảnh.

### 3.2 Bốn lớp phương tiện

Nhãn archive đêm mang ID 4–7; mã nhập liệu ánh xạ về cùng bốn lớp 0 xe máy, 1 ô tô, 2 xe buýt và 3 xe tải. Tập DS dùng YOLO mặc định để tạo box `yolo_auto`. Tổng số khung xe trong bản chụp là 370.462: 366.906 từ YOLO archive và 3.556 box tự gợi ý trên DS. Box tự gợi ý chưa phải Gold và có thể bỏ sót xe nhỏ, bị che hoặc dưới góc drone.

![Hình 2 Phân bố lớp phương tiện theo điều kiện sáng](figures/fig2_vehicle_classes.png)

### 3.3 Hạn chế rò rỉ dữ liệu

Tên file `.rf.` cho biết nhiều ảnh là bản biến đổi của cùng frame. Nếu chia từng file ngẫu nhiên, ảnh gần giống nhau có thể ở cả train và test. Dự án giữ một ảnh đại diện theo `base_frame_id`, kiểm tra hash nội dung rồi chia theo nhóm frame hoặc nhóm camera. Split `v1_full` có 22.647 ảnh train, 4.854 val và 4.851 test; bản QA trước ghi nhận không có frame gốc hoặc SHA 256 trùng giữa các tập. `image_ds` chỉ được đưa vào `external_test` khi nhãn cấp ảnh là `manual_verified`. Kiểm tra chống rò rỉ cần chạy lại khi thay dữ liệu hoặc phiên bản split.

## 4. Phương pháp gán nhãn và phân tích khám phá

### 4.1 Hai tầng nhãn

Tầng thứ nhất gồm box phương tiện chuẩn YOLO. Tầng thứ hai là mức 0 thông thoáng, 1 đông đúc, 2 đông đặc. Trọng số PCU dự án dùng là 0,25 cho xe máy, 1 cho ô tô, 2 cho xe buýt và 2,5 cho xe tải. Điểm PCU bằng tổng số xe từng lớp nhân trọng số; diện tích chiếm dụng là diện tích **hợp** các box trên lưới 100×100, tránh cộng hai lần vùng chồng lấp. `v1_pcu_area` dùng phân vị theo camera khi có ít nhất 100 ảnh đại diện, nếu không thì dùng nhóm điều kiện sáng. Mức 2 có nhãn nhị phân 1; mức 0 và 1 có nhãn nhị phân 0.

Đây là nhãn mật độ được sinh từ chính box và công thức quy tắc. Nó không chứa vận tốc, thời gian dừng, tín hiệu đèn hoặc xác nhận ùn tắc ngoài thực địa. Giao diện review cho phép thêm box và người duyệt xác nhận riêng mức cấp ảnh. Việc lưu box không tự tạo `manual_verified`; sau khi thay box cần tính lại PCU và diện tích trước khi xuất split. Bản hiện tại mới có 3/339 ảnh DS được xác nhận mức cấp ảnh, chưa đủ một tập Gold đa dạng.

### 4.2 Kết quả EDA

| Mức proxy | Số ảnh | Tỷ trọng | PCU trung bình | Diện tích box trung bình |
| --- | ---: | ---: | ---: | ---: |
| 0 thông thoáng | 17.106 | 34,6% | 2,95 | 3,46% |
| 1 đông đúc | 24.082 | 48,7% | 3,88 | 5,64% |
| 2 đông đặc | 8.234 | 16,7% | Xấp xỉ 11,92 với phần lớn mẫu tự sinh | Xấp xỉ 19,04% với phần lớn mẫu tự sinh |

Ở mức 2 có 8.231 nhãn quy tắc và 3 nhãn người duyệt trong bản chụp thống kê. Do phân phối lệch lớp, accuracy một mình không đủ; cần báo precision, recall, specificity, F1, AUC và ma trận nhầm lẫn. Phân bố ngày/đêm khác nhau có thể do thành phần giao thông, lựa chọn nguồn ảnh và sai số detector; chưa thể quy nguyên nhân cho hành vi giao thông chỉ từ tần suất box.

![Hình 3 Phân bố nhãn proxy và điểm PCU](figures/fig3_congestion_distribution.png)

## 5. Mô hình phân tích ảnh

### 5.1 Baseline CNN

Nhánh CNN trong mã hỗ trợ MobileNetV3 Small, ResNet18, EfficientNet B0 và ConvNeXt Tiny. Ảnh được đổi kích thước, chuẩn hóa RGB và học chuyển giao. Checkpoint MobileNetV3 cũ được đánh giá trên `v1_full/test`, nhưng metadata hiện không chứa đầy đủ epochs và số mẫu train. Việc ảnh 1280×720 giảm về 224×224 có thể làm mất chi tiết xe nhỏ; đó là **giả thuyết cần thí nghiệm đối chứng**, chưa phải nguyên nhân được chứng minh cho điểm baseline thấp. ConvNeXt 384 hiện chỉ có lượt smoke train, chưa phải so sánh đầy đủ.

### 5.2 Hybrid dùng đặc trưng phương tiện

Nhánh hybrid dùng YOLO để phát hiện xe lúc suy luận và MLP 9 đặc trưng gồm số xe bốn lớp, tổng xe, PCU, diện tích hợp box toàn ảnh, điều kiện sáng và PCU trên mỗi xe. Checkpoint hiện lưu phiên bản schema đặc trưng và lưới diện tích. Khi huấn luyện/đánh giá trên `v1_full`, đặc trưng lấy từ box và chỉ số đã lưu trong MySQL; khi dùng ảnh mới, đặc trưng phụ thuộc box detector thực. Vì vậy điểm test trong mục 7 đo khả năng học nhãn proxy từ đặc trưng lưu trữ, **chưa phải phép đo đầu cuối trên ảnh thực địa**. ROI trong giao diện giúp tính số xe/diện tích vùng đường cho phần quy tắc; đặc trưng MLP được thiết kế theo toàn ảnh để giữ cùng định nghĩa với lúc train.

## 6. Pipeline video

Video được lấy mẫu frame, phát hiện xe, gắn ID theo vết bằng ByteTrack hoặc BoT SORT, lọc theo ROI rồi tính PCU, diện tích, vận tốc tương đối, tỷ lệ xe dừng và số xe cắt vạch ảo. Bộ phân tích thời gian làm mượt theo cửa sổ 15 giây và giữ trạng thái bằng hysteresis; mặc định cần khoảng xác nhận 25 giây cho mức 2. ByteTrack và BoT SORT là các phương pháp theo vết đã công bố [3], [4], nhưng hiệu năng của chúng trên clip dự án phụ thuộc chất lượng phát hiện xe và góc camera.

Ví dụ thử nghiệm cho thấy model COCO mặc định khó phát hiện xe trong một clip drone nhìn từ trên cao; đó là dấu hiệu khác biệt miền, chưa đủ để kết luận định lượng cho mọi video drone. Clip cao tốc có thể đông xe mà xe vẫn chuyển động nhanh; đầu ra của pipeline trên clip này là minh họa logic xử lý, chưa phải bằng chứng phân loại đúng nếu thiếu người duyệt sự kiện. Video kết quả hiện dùng codec MP4V, cần xác minh khả năng phát trên trình duyệt đích.

Manifest `data/videos/gt.csv` có 5 dòng mức 0/1/2 cho năm clip. Đối chiếu thời lượng file cho thấy clip drone dài khoảng 16,67 giây nhưng nhãn chỉ phủ 0–8 giây; các clip khác cũng có phần cuối chưa gắn nhãn đến đúng thời lượng. Chưa có chứng cứ người duyệt độc lập. Bộ ghép event hiện coi mọi giao thời gian dương là khớp, chưa dùng IoU tối thiểu 0,5. Vì vậy không đưa event F1 hay tỷ lệ báo nhầm đèn đỏ thành kết luận thực nghiệm của báo cáo này.

## 7. Kết quả thực nghiệm ảnh

### 7.1 Bảng chỉ số trên nhãn proxy

| Chỉ số trên `v1_full/test` | MobileNetV3 cũ | MLP trên đặc trưng lưu trữ |
| --- | ---: | ---: |
| Accuracy nhị phân | 0,5978 | 0,9462 |
| Recall mức 2 | 0,4287 | 0,8723 |
| Specificity | 0,6351 | 0,9625 |
| Precision mức 2 | 0,2059 | 0,8370 |
| F1 mức 2 | 0,2782 | 0,8543 |
| ROC AUC | 0,5511 | 0,9854 |
| TN / FP / FN / TP | 2524 / 1450 / 501 / 376 | 3825 / 149 / 112 / 765 |

Các giá trị đọc từ `outputs/reports/v1_full_test.json` và `outputs/reports/hybrid_mlp_v1_full_feature_v1_20261211_test.json`. MLP cũng đạt accuracy ba lớp 0,7811 và macro F1 0,7934 trên nhãn proxy. Có thể kết luận MLP phù hợp hơn với **quy tắc tạo nhãn** trong thí nghiệm này; không thể suy rộng thành tỷ lệ phát hiện ùn tắc thực tế. Hai nhánh chưa được train/evaluate theo một giao thức đối chứng công bằng về dữ liệu đầu vào và ngân sách huấn luyện. Điểm `score_level_2` lúc suy luận chưa được hiệu chuẩn xác suất.

![Hình 4 So sánh chỉ số ảnh trên nhãn proxy](figures/fig4_model_comparison.png)

### 7.2 Kiểm tra phần mềm và giao diện

Dự án có giao diện local cho ảnh, video, ROI, lịch sử MySQL và giao diện riêng để duyệt nhãn ảnh. Bộ 41 unit test đã đạt tại lần rà soát mã; kiểm thử đó xác nhận hợp đồng chức năng và trường hợp biên đã viết, không thay thế đánh giá chất lượng AI. QA ngày 28/11 chỉ bao phủ pipeline ảnh phiên bản trước. Cần kiểm tra lại trên trình duyệt, file video dài, ca đèn đỏ, camera drone và bộ Gold trước khi nghiệm thu hệ thống mới.

## 8. Thảo luận giới hạn và hướng hoàn thiện

Thứ nhất, nhãn proxy được tính từ box và PCU; MLP học trên cùng nhóm đặc trưng nên điểm cao có một phần quan hệ gần với công thức nhãn. Thứ hai, `external_test` DS mới có ba nhãn cấp ảnh người duyệt trong bản chụp hiện có; cần gắn nhãn nhiều camera, ngày/đêm và các mức để đo khác biệt miền. Thứ ba, box tự động có thể sai ở đêm hoặc góc drone; cần bbox Gold độc lập để đánh giá detector trước khi so sánh checkpoint `.pt` và `.onnx`. Thứ tư, video GT cần được gắn nhãn liên tục hết clip, có rubric cho dừng đèn đỏ và hai người duyệt kiểm tra bất đồng. Thứ năm, bộ đếm event cần so khớp một đối một với ngưỡng giao theo thời gian được chốt trước.

Quy trình tiếp theo là: hoàn thiện rubric; duyệt ảnh DS và khóa một `external_test` không dùng để chọn model; xác nhận nguồn và toàn bộ khoảng nhãn video; huấn luyện/so sánh CNN với MLP trong giao thức cùng ngân sách; đo detector và pipeline video trên Gold; sau cùng mới chốt ngưỡng hoặc ensemble. Dự báo tương lai là bài toán khác, đòi chuỗi thời gian dài và nhãn sự kiện tương lai; hệ thống hiện tại mới nhận biết trạng thái trong ảnh/clip đầu vào.

## 9. Kết luận

Đồ án đã tạo được một hệ thống dữ liệu có cấu trúc và ứng dụng local cho phát hiện xe, tính proxy mật độ ảnh và phân tích video theo thời gian. Split theo frame cùng kiểm tra hash hạn chế rò rỉ từ ảnh augment. Kết quả MLP trên `v1_full/test` cho thấy khả năng tái hiện nhãn proxy tốt hơn checkpoint MobileNetV3 cũ trong điều kiện đã ghi nhận. Kết luận về ùn tắc thực địa, mức độ chính xác của video và khả năng tổng quát sang camera mới vẫn để mở cho giai đoạn Gold Set và đánh giá độc lập.

## Tài liệu tham khảo

[1] AIHub. “SoICT Hackathon 2024 Traffic Vehicle Detection.” https://aihub.ml/competitions/755 (truy cập 11/12/2026).  
[2] UIT Together Research Group. “UIT ADrone Dataset.” https://uit-together.github.io/datasets/UIT-ADrone/ (truy cập 11/12/2026).  
[3] Zhang và cộng sự. “ByteTrack Multi Object Tracking by Associating Every Detection Box.” ECCV 2022. https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf  
[4] Aharon, Orfaig và Bobrovsky. “BoT SORT Robust Associations Multi Pedestrian Tracking.” 2022. https://arxiv.org/abs/2206.14651  
[5] Dự án ITS. `docs/report/report_stats.json`; `outputs/reports/v1_full_test.json`; `outputs/reports/hybrid_mlp_v1_full_feature_v1_20261211_test.json`; `README.md`; mã nguồn và cấu hình tại `D:\Master\ITS`, bản chụp 11/12/2026.

