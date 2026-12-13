# Chưng Cất Tri Thức Bayesian (BKD) & Định Lượng Bất Định

* **Nguồn chính:** Luyang Fang, Yongkai Chen, Wenxuan Zhong, Ping Ma (2024), *Bayesian Knowledge Distillation: A Bayesian Perspective of Distillation with Uncertainty Quantification*, **ICML 2024** (PMLR 235).
* **Nguồn bổ trợ:** Geoffrey Hinton, Oriol Vinyals, Jeff Dean (2015), *Distilling the Knowledge in a Neural Network* (Mục 5.3 về phân cụm lớp chuyên biệt).
* **Vai trò trong luận văn:** Nền tảng lý thuyết toán học nối giữa Chưng cất tri thức (KD) và suy luận xác suất Bayesian, đồng thời cung cấp góc nhìn thống kê về độ hiệu chỉnh và độ bất định của mô hình Student.

---

## 1. Động lực và Khung Chưng cất Tri thức truyền thống (KD)

* **Vấn đề:** KD (Hinton et al., 2015) rất hiệu quả trong nén mô hình nhưng thiếu giải thích thống kê minh bạch về cơ chế hoạt động và thiếu công cụ định lượng bất định (*uncertainty quantification*) cho mô hình Student.
* **Công thức KD chuẩn:** Cho tập huấn luyện $D = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ và xác suất dự đoán lớp của Teacher $\mathbf{p} = \{\mathbf{p}_i\}_{i=1}^N$ với $\mathbf{p}_i = (p_{i1}, \dots, p_{iK})^T$. Mô hình Student $\mathbf{h}(\cdot, \boldsymbol{\theta})$ được huấn luyện bằng cách cực tiểu hóa hàm mất mát kết hợp:
  $$M_s = \arg\min_{\boldsymbol{\theta} \in \mathbb{R}^d} \left\{ L(\mathbf{h}(\cdot, \boldsymbol{\theta}); D) + \lambda \tilde{L}(\mathbf{h}(\cdot, \boldsymbol{\theta}); D, \mathbf{p}) \right\}$$
  Trong đó $\lambda$ là trọng số cân bằng giữa mất mát trên nhãn thật và mất mát sai khác so với phân phối Teacher.

---

## 2. Mô hình Chưng cất Tri thức Bayesian (BKD)

### 2.1. Tiên nghiệm có thông tin từ Teacher (Teacher-Informed Prior)
BKD coi tham số $\boldsymbol{\theta}$ của mô hình Student là biến ngẫu nhiên và thiết lập mô hình Bayesian gồm hai thành phần:
1. **Hàm hợp lý (Likelihood):** Mất mát cross-entropy giữa xác suất dự đoán của Student $\mathbf{q}_i = \mathbf{h}(\mathbf{x}_i, \boldsymbol{\theta})$ và nhãn thật $y_i$ trên tập dữ liệu $D$.
2. **Phân phối tiên nghiệm (Teacher-Informed Prior):** Thành phần điều chuẩn do Teacher áp đặt được mô hình hóa thành phân phối tiên nghiệm trên tham số $\boldsymbol{\theta}$, dựa trên xác suất dự đoán $\mathbf{p}_i$ của Teacher.
3. **Phát hiện lý thuyết cốt lõi:** Cực tiểu hóa hàm mất mát KD truyền thống $L_{\text{KD}}$ **tương đương toán học** với việc tìm điểm cực đại hậu nghiệm (*posterior mode* / MAP estimation) trong mô hình BKD. Điều này giải thích minh bạch vì sao KD giúp giảm phương sai dự đoán và cải thiện hiệu năng Student.

### 2.2. Thuật toán lấy mẫu hậu nghiệm bằng SGLD
Thay vì chỉ lấy một điểm ước lượng (posterior mode), BKD sử dụng **Stochastic Gradient Langevin Dynamics (SGLD)** để tạo các mẫu Monte Carlo $\{\boldsymbol{\theta}^{(j)}\}_{j=1}^r$ từ toàn bộ phân phối hậu nghiệm của $\boldsymbol{\theta}$:
$$\boldsymbol{\theta}^{(j)} = \boldsymbol{\theta}^{(j-1)} - \tau \nabla_{\boldsymbol{\theta}} L_{\text{KD}}(\mathbf{h}(\cdot, \boldsymbol{\theta}); D^{(j)}, \mathbf{p}, \lambda) + \sqrt{2\tau}\,\boldsymbol{\xi}^{(j)}$$
Hay viết tường minh trên mini-batch $D^{(j)}$ kích thước $m$:
$$\boldsymbol{\theta}^{(j)} = \boldsymbol{\theta}^{(j-1)} + \tau \sum_{i=1}^{m} \sum_{k=1}^{K} \frac{y_{ik}^{(j)} + \lambda p_{ik}^{(j)}}{h_k(\mathbf{x}_i^{(j)}, \boldsymbol{\theta})} \nabla_{\boldsymbol{\theta}} h_k(\mathbf{x}_i^{(j)}, \boldsymbol{\theta}) + \sqrt{2\tau}\,\boldsymbol{\xi}^{(j)}$$
Trong đó $\tau$ là bước nhảy (*step size*) và $\boldsymbol{\xi}^{(j)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ là nhiễu Gaussian có kiểm soát. Khi $j \rightarrow \infty$ và $\tau \rightarrow 0$, phân phối của $\boldsymbol{\theta}^{(j)}$ hội tụ về phân phối hậu nghiệm dừng $\pi(\boldsymbol{\theta})$.

### 2.3. Định lượng bất định (Uncertainty Quantification)
* Từ tập mẫu MC $\{\hat{\mathbf{q}}_i^{(j)} = \mathbf{h}(\tilde{\mathbf{x}}_i, \boldsymbol{\theta}^{(j)})\}_{j=1}^r$ trên dữ liệu mới, BKD dùng thước đo **Deviance** để định lượng độ bất định và xây dựng **khoảng tin cậy (Credible Interval)** ở mức $1 - \alpha$:
  $$\mathbb{E}_{\mathbf{q}_i}\left[ \mathbb{E}_{\mathbf{y} \sim \text{Mul}(1, \mathbf{q}_i)} \left( \mathbf{1}\{\text{dev}(\mathbf{y}, \mathbf{q}_i) \le \tau_i\} \right) \right] = 1 - \alpha$$
* **Quy luật thực nghiệm:** Các điểm dữ liệu có xác suất dự đoán gần $0.5$ có giá trị *mean deviance* cao nhất (độ bất định lớn nhất), hỗ trợ tốt các tác vụ như phát hiện ngoại lai (*outlier detection*) và xếp hạng bất định (*uncertainty ranking*).

---

## 3. Kết quả thực nghiệm nổi bật của BKD

* **Độ chính xác phân loại (Table 2):** BKD đạt độ chính xác ngang bằng hoặc nhỉnh hơn KD gốc và vượt BNN chuẩn (ví dụ trên CIFAR-100: Teacher $0.929$, Orig KD $0.841$, BNN $0.787$, **BKD $0.842$**; trên CIFAR-10: Orig KD $0.963$, BNN $0.906$, **BKD $0.964$**).
* **Độ chính xác ước lượng xác suất (Table 4 — Simulation):** BKD giảm sai số tuyệt đối trung bình (**MAE**) của xác suất lớp xuống gần một nửa so với các phương pháp khác (ví dụ Scenario 1: Teacher MAE $0.069$, Orig KD $0.027$, **BKD $0.023$**; Scenario 2: Orig KD $0.088$, **BKD $0.028$**).
* **Tỷ lệ bao phủ (Coverage Rate — Table 6 & Fig. 8):** Ở mức tin cậy $0.95$, tỷ lệ bao phủ thực nghiệm của BKD hội tụ sát ngưỡng lý thuyết ($0.9473$ – $0.9504$) với độ lệch chuẩn nhỏ hơn rõ rệt so với BNN và Dropout.

---

## 4. Ghi chú bổ sung từ Hinton et al. (2015) — Mục 5.3
* Khi không gian lớp quá lớn, có thể gom nhóm các lớp mà mô hình tổng quát (*generalist*) thường nhầm lẫn thành các cụm $S_m$ cho từng mô hình chuyên biệt (*specialist*) bằng cách áp dụng thuật toán **K-means** lên các cột của **ma trận hiệp phương sai dự đoán** mà không cần dùng đến nhãn thật.

---

## 5. Ứng dụng trực tiếp vào luận văn
1. **Chưng cất vào tham số CPT của BBN:** Ý tưởng *Teacher-Informed Prior* của BKD tương thích tự nhiên với ước lượng Bayesian cho bảng CPT trong `pgmpy` (ví dụ dùng phân phối Teacher làm tiên nghiệm Dirichlet hoặc pseudo-counts kết hợp với tần suất quan sát từ nhãn thật).
2. **Hàm mục tiêu & Hiệu chỉnh:** Kết hợp Negative Log-Likelihood (nhãn thật) + KL Divergence với Teacher + phạt độ phức tạp đồ thị, đồng thời đánh giá chất lượng xác suất bằng NLL, Brier Score và ECE thay vì chỉ nhìn vào Accuracy@1.