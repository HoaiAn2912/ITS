# AgentMove: Khung Tác Tử LLM Cho Dự Đoán Địa Điểm Tiếp Theo (Zero-Shot)

* **Nguồn:** Jie Feng et al. (2025), *Proceedings of NAACL 2025 (Volume 1: Long Papers)*, trang 1322–1338.
* **Vai trò trong luận văn:** Mô hình Thầy (Teacher Model) dùng để sinh tín hiệu chưng cất (*top-1*, *top-k*, phân phối xác suất nếu có) trên tập huấn luyện.

---

## 1. Định nghĩa bài toán & Đóng góp chính
* **Định nghĩa:** Cho dữ liệu lịch sử di chuyển cá nhân gồm ngữ cảnh gần $C_u$, lịch sử dài hạn $H_u$, và tri thức bên ngoài $K$ (như thông tin không gian địa lý toàn cầu), mục tiêu là học ánh xạ dự đoán địa điểm tiếp theo $p_{n+1}$ mà người dùng $u$ sẽ ghé thăm:
  $$f : (C_u, H_u, K) \rightarrow p_{n+1}$$
* **Khác biệt cốt lõi:** Mô hình học sâu (Deep Learning) cần thu thập dữ liệu huấn luyện trước nên không thể chạy trực tiếp ở kịch bản *zero-shot*, trong khi tác tử LLM kết hợp bộ nhớ tường minh, quy trình cấu trúc và công cụ bên ngoài có thể áp dụng trực tiếp cho nhiều thành phố khác nhau.
* **Hiệu quả thực nghiệm:** Vượt trội các baseline tốt nhất với mức cải thiện từ $3.33\%$ đến $8.57\%$ trên 12 thành phố, đồng thời ổn định hơn và giảm thiên lệch địa lý khi thay đổi LLM lõi.

---

## 2. Kiến trúc 5 bước và 3 mô-đun cốt lõi

AgentMove phân rã bài toán dự đoán di chuyển (**Bước 1: Mobility Prediction Task Decomposition**) thành 3 khía cạnh hành vi, xử lý qua 3 mô-đun chuyên biệt trước khi tổng hợp ở **Bước 5: Reasoning & Prediction**.

### 2.1. Mô-đun Bộ nhớ Không gian – Thời gian (Spatial-Temporal Memory — STM)
Chịu trách nhiệm khai thác **quy luật di chuyển cá nhân** (đặc biệt là hành vi quay lại — *returning behavior*). Gồm 2 cơ chế:
* **Ghi bộ nhớ (Memory Writing):**
  * *Bộ nhớ dài hạn (Long-term Memory)* từ $H_u$: (1) Ánh xạ địa điểm sang danh mục (*location to category mapping*), (2) Top-$k$ khung giờ và địa điểm hoạt động tích cực nhất, (3) Tần suất ghé thăm địa điểm, (4) Ma trận chuyển tiếp (*transition matrix*) biểu diễn xác suất chuyển đổi giữa các địa điểm.
  * *Bộ nhớ ngắn hạn (Short-term Memory)* từ $C_u$: (1) Chuỗi thời gian các lần ghé thăm gần đây, (2) Tần suất ghé thăm ngắn hạn, (3) Chi tiết lần ghé thăm gần nhất.
* **Đọc bộ nhớ (Memory Reading):**
  * Sinh prompt hồ sơ người dùng (*User Profile Prompt*) tóm tắt giờ cao điểm, địa điểm ưa thích và liên kết không gian–thời gian, sau đó hợp nhất thành bản tóm tắt không gian–thời gian ngắn gọn đưa vào prompt chính.

### 2.2. Bộ sinh Tri thức Thế giới (World Knowledge Generator — WKG)
Chịu trách nhiệm mô hình hóa **cấu trúc đô thị đa tầng** và **hành vi khám phá** (*exploring behavior*).
* **Cơ chế căn chỉnh không gian:** Trích xuất địa chỉ văn bản có cấu trúc (từ OpenStreetMap / Nominatim reverse API) theo 4 cấp bậc hành chính: `administrative` (quận/khu vực) $\rightarrow$ `subdistrict` (phường/khu phố) $\rightarrow$ `street` (tuyến đường) $\rightarrow$ `poi` (tòa nhà/địa điểm).
* **Sinh ứng viên khám phá:** Prompt LLM dựa trên tần suất ghé thăm từng khu vực và xác suất chuyển đổi giữa các khu hành chính để đề xuất danh sách `subdistricts` và `POIs` tiềm năng.

### 2.3. Bộ trích xuất Tri thức Tập thể (Collective Knowledge Extractor — CKE)
Chịu trách nhiệm khai thác **quy luật di chuyển chia sẻ giữa cộng đồng người dùng**.
* **Đồ thị chuyển tiếp toàn cục:** Dùng thư viện `NetworkX` làm công cụ ngoài để gộp chuỗi chuyển tiếp địa điểm của nhiều người dùng thành một đồ thị địa điểm (*Location Transition Graph*).
* **Suy luận trên đồ thị:** Truy vấn các nút láng giềng $k$-hop (mặc định 1-hop) từ địa điểm hiện tại (hoặc $n$ địa điểm gần nhất), lọc bỏ các địa điểm đã có trong ngữ cảnh gần và dùng LLM chọn lọc các ứng viên sáng giá nhất.

### 2.4. Tổng hợp và Dự đoán (Summarization and Prediction)
Gộp toàn bộ đầu ra từ STM, WKG, CKE cùng dữ liệu `historical_stays`, `context_stays`, `target_stay` vào một prompt cuối. Đầu ra bắt buộc định dạng JSON gồm:
* `"prediction"`: Danh sách ID của 5 địa điểm có xác suất cao nhất, xếp hạng giảm dần.
* `"reason"`: Giải thích ngắn gọn làm cơ sở cho dự đoán.

---

## 3. Thiết lập thực nghiệm & Kết quả Ablation

* **Dữ liệu:**
  * *Foursquare (toàn cầu):* Check-in tại 415 thành phố trong 18 tháng (04/2012 – 09/2013).
  * *ISP GPS (Thượng Hải):* 325.215 bản ghi mạng di động (04/2016), công bố tháng 06/2024 (nằm ngoài dữ liệu huấn luyện của LLM để tránh rò rỉ dữ liệu).
* **Đối chứng (Baselines):** FPMC; 5 mô hình học sâu (RNN, DeepMove, LSTPM, GETNext, STHGCN — triển khai qua LibCity và mã nguồn gốc); 3 mô hình LLM (LLM-Mob, LLM-ZS, LLM-Move).
* **Thước đo:** `Accuracy@1`, `Accuracy@5`, `NDCG@5`.

### Bảng kết quả Ablation Study (Trích từ Table 2)

| Mô hình | FSQ@SaoPaulo (Acc@1 / Acc@5 / NDCG@5) | ISP@Shanghai (Acc@1 / Acc@5 / NDCG@5) |
| :--- | :---: | :---: |
| `base` (tương tự LLM-ZS) | 0.165 / 0.385 / 0.277 | 0.170 / 0.425 / 0.298 |
| `+STM` | 0.190 / 0.315 / 0.255 | 0.170 / 0.445 / 0.312 |
| `+WKG` | 0.175 / 0.365 / 0.269 | 0.155 / 0.390 / 0.276 |
| `+CKE` | 0.175 / 0.380 / 0.275 | 0.175 / 0.465 / 0.317 |
| `+STM+WKG` | 0.240 / 0.390 / 0.317 | 0.215 / 0.455 / 0.342 |
| **AgentMove (Đầy đủ)** | **0.230 / 0.415 / 0.326** | **0.190 / 0.450 / 0.329** |
| *Cải thiện so với base* | *+45.45% / +7.79% / +17.99%* | *+11.76% / +5.88% / +10.30%* |

---

## 4. Ứng dụng trực tiếp vào luận văn
1. **Thiết kế biến đầu vào cho BBN Student:** Các đặc trưng mà STM và WKG sử dụng (khung giờ hoạt động, danh mục địa điểm trước đó, khu vực/subdistrict, tần suất lặp lại chuyển tiếp) chính là cơ sở trực tiếp để định nghĩa tập nút (biến rời rạc) cho mạng BBN.
2. **Thu thập tín hiệu Teacher:** Đầu ra JSON của AgentMove cung cấp danh sách xếp hạng top-5 (`prediction`). Cần tách biệt rõ thứ hạng văn bản này với xác suất đã hiệu chỉnh khi thực hiện chưng cất sang BBN.