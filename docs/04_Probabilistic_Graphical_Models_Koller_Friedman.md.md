# Mô Hình Đồ Thị Xác Suất (PGM) & Mạng Niềm Tin Bayesian

* **Nguồn:** Daphne Koller & Nir Friedman (2009), *Probabilistic Graphical Models: Principles and Techniques*, MIT Press.
* **Vai trò trong luận văn:** Nền tảng lý thuyết cốt lõi cho mô hình Student (Mạng niềm tin Bayesian — BBN), cách biểu diễn cấu trúc, ước lượng tham số và học cấu trúc đồ thị có ràng buộc.

---

## 1. Biểu diễn khai báo (Declarative Representation)
* **Nguyên lý tách biệt Tri thức và Suy luận:** Một mô hình đồ thị xác suất mã hóa tri thức miền dưới dạng cấu trúc toán học tường minh có ngữ nghĩa rõ ràng, tách biệt hoàn toàn khỏi các thuật toán suy luận và học máy.
* **Lợi ích thực tiễn:**
  * Dùng chung một bộ công cụ thuật toán suy luận (như Variable Elimination, Belief Propagation, MCMC) cho nhiều bài toán khác nhau.
  * Có thể cải tiến mô hình (thêm biến ngữ cảnh, thay đổi cấu trúc cạnh) mà không phải viết lại thuật toán suy luận.
  * Kết hợp tri thức chuyên gia (chọn thuộc tính, ràng buộc phụ thuộc chính) với học tự động từ dữ liệu để tạo ra mô hình gọn nhẹ, giải thích được và khả thi về mặt tính toán.

---

## 2. Kiểm soát độ phức tạp CPT & Mô hình hóa cục bộ

### 2.1. Mạng tương đồng (Similarity Networks & Multinets)
* Giải quyết vấn đề bùng nổ kích thước bảng xác suất có điều kiện (CPT) khi biến cha có nhiều trạng thái.
* Nếu hai nhóm giá trị của biến lớp $C$ có cùng phân phối có điều kiện $P(X \mid C = c)$ hoặc thỏa mãn tính độc lập theo ngữ cảnh (*context-specific independence*), ta chỉ cần lưu số lượng phân phối phân biệt tối thiểu thay vì toàn bộ bảng đầy đủ.

### 2.2. Mô hình phân phối tham số hóa (Noisy-OR / Noisy-MAX)
* Cho phép giảm số tham số cần ước lượng từ cấp số nhân theo số nút cha xuống tuyến tính trong các mạng lớn (như mạng chẩn đoán y khoa QMR-DT với hơn 500 bệnh và 4.000 triệu chứng).

---

## 3. Mô hình dựa trên Khuôn mẫu (Template-Based Models)

Khi miền dữ liệu có cấu trúc lặp lại (nhiều người dùng, nhiều bước thời gian, nhiều địa điểm), PGM định nghĩa mô hình ở **cấp khuôn mẫu (template level)** với tham số chia sẻ, sau đó khởi tạo thành **mạng nền (ground network)** cụ thể thông qua quy trình **KBMC (Knowledge-Based Model Construction)**:

* **Plate Models:** Biểu diễn cấu trúc lặp và chia sẻ tham số trên tập đối tượng (ví dụ: mô hình Naive Bayes đa thức và *Latent Dirichlet Allocation — LDA* cho văn bản, trong đó phân phối chủ đề $\boldsymbol{\theta}(d)$ được sinh từ phân phối tiên nghiệm Dirichlet với siêu tham số $\boldsymbol{\alpha}$).
* **Mạng Bayesian Động (Dynamic Bayesian Networks — DBNs):** Gồm mạng khởi tạo thời điểm $0$ ($B_0$) và mạng chuyển tiếp ($B_{\rightarrow}$) áp dụng lặp lại cho mọi lát cắt thời gian. Mạng chuyển tiếp phải là DAG hợp lệ và không có cạnh đi ngược vào biến quá khứ.
* **Mô hình quan hệ xác suất (PRMs) & Trường ngẫu nhiên có điều kiện (CRFs):** Mô hình hóa phụ thuộc tuần tự hoặc quan hệ giữa các thực thể liên kết (như gán nhãn chuỗi BIO trong nhận dạng thực thể, phân loại tập thể trang web, hoặc đối sánh trích dẫn).

---

## 4. Học cấu trúc & Ước lượng tham số (Chương 17 & 18)

### 4.1. Không gian giả thuyết & Hàm chấm điểm phân rã (Decomposable Scores)
* **Tính phân rã:** Nhờ tính độc lập tham số toàn cục, hàm hợp lý và xác suất hậu nghiệm phân rã theo từng biến và tập nút cha $\text{Pa}_X$ của nó.
* **Điểm BIC (Bayesian Information Criterion):**
  $$\text{Score}_{\text{BIC}}(\mathcal{G} : \mathcal{D}) = \ell(\hat{\theta}_{\mathcal{G}} : \mathcal{D}) - \frac{\log M}{2} \text{Dim}[\mathcal{G}]$$
  Kết hợp log-likelihood của dữ liệu với **thành phần phạt theo số lượng tham số** ($\text{Dim}[\mathcal{G}]$), tự động tạo hiệu ứng *Ockham's razor* (tránh mạng quá phức tạp và chống overfitting).
* **Điểm Bayesian (Marginal Likelihood / BDeu):** Tích phân hóa trên tiên nghiệm tham số (thường dùng tiên nghiệm Dirichlet cho biến rời rạc).

### 4.2. Thuật toán tìm kiếm cấu trúc (Structure Search)
* Sử dụng tìm kiếm tham lam (như Hill Climbing) với các toán tử: **thêm cạnh (edge addition)**, **xóa cạnh (edge deletion)**, và **đảo chiều cạnh (edge reversal)**.
* **Ràng buộc hợp lệ:** Sau mỗi bước biến đổi phải kiểm tra tính không chu trình (DAG) và các ràng buộc miền (ví dụ trong DBN không được đảo cạnh thời gian $A \rightarrow A'$; giới hạn bậc vào tối đa *max in-degree* để khống chế kích thước CPT).

---

## 5. Ứng dụng trực tiếp vào luận văn
1. **Ràng buộc cấu trúc BBN trong `pgmpy`:** Sử dụng điểm BIC/BDeu kết hợp thuật toán Hill Climbing có giới hạn `max_indegree` và ràng buộc thứ tự thời gian (biến quá khứ không nhận cạnh từ biến đích tương lai) để học cấu trúc DAG gọn nhẹ.
2. **Ước lượng tham số CPT bằng Bayesian Estimation:** Áp dụng tiên nghiệm Dirichlet (tương tự cơ chế trong chương 17) để làm mượt xác suất khi gặp tổ hợp trạng thái thưa (lịch sử người dùng ít) và tích hợp tín hiệu chưng cất từ Teacher.
3. **Diễn giải khoa học:** Lưu ý các cạnh học được từ dữ liệu quan sát bằng điểm BIC/Bayesian phản ánh tính phụ thuộc thống kê (d-separation / active trails), không mặc nhiên khẳng định quan hệ nhân quả.