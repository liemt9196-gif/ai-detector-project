# Project Specification: Hệ thống Học máy Đa nhiệm (Multi-task) và Đa phương thức (Multimodalities: Text + Image) hỗ trợ Giảng viên sàng lọc tỷ lệ nội dung do AI tạo ra

> **Mục đích tài liệu:** File này tổng hợp toàn bộ thông tin, yêu cầu môn học, phạm vi dữ liệu, **6 thuật toán chính (chia đều 3 thành viên × 2 thuật toán)**, phân công nhóm và cấu trúc báo cáo cuối kỳ. Dùng để hướng dẫn triển khai chi tiết từng bước (code, thực nghiệm, demo, báo cáo).

## 1. Thông tin tổng quan

* **Môn học:** Học máy (Machine Learning) — Project cuối kỳ.
* **Quy mô nhóm:** 3 thành viên (mỗi thành viên phụ trách **2 thuật toán chính**).
* **Môi trường thực thi:** Hoàn toàn trên **laptop cá nhân** (CPU, không yêu cầu GPU rời).
* **Ngôn ngữ văn bản chính:** **Tiếng Việt**.
* **Góc nhìn bài toán (Use Case):** Đứng từ góc nhìn của **giảng viên trong mùa chấm bài cuối kỳ**, sử dụng hệ thống như một trợ lý *human-in-the-loop* để sàng lọc ưu tiên các bài nộp (`.docx`, `.pdf`, `.txt`, hình ảnh), ước lượng tỷ lệ `% AI`, chấm xác suất AI từng câu và trực quan hóa suy luận của cả 6 thuật toán — **không tự động kết tội hay trừ điểm tự động**.
* **Định hướng đề tài:** **Multi-task Learning** *(học đa nhiệm trên biểu diễn đặc trưng dùng chung — Shared Multimodal Representation)* + **Multimodalities** *(đa phương thức: Text tiếng Việt + Image)*, mở rộng thêm tác vụ gắn 4 nhãn ở Task 2.

### Tên đề tài chính thức

* *Xây dựng hệ thống Học máy đa nhiệm (Multi-task) và đa phương thức (Multimodalities: Text và Image) hỗ trợ giảng viên sàng lọc nội dung do AI tạo ra trong báo cáo học thuật tiếng Việt.*

## 2. Yêu cầu cốt lõi & Ràng buộc kỹ thuật

1. **Bắt buộc có:**
   * **Multi-task Learning** (thực hiện đồng thời 4 tác vụ trên cùng biểu diễn đặc trưng đa phương thức: Hồi quy `% AI`, Phân loại 4 thẻ mở rộng, Phân loại mức cảnh báo, và Phân cụm/Ngoại lai).
   * **Multimodalities (Text + Image):** kết hợp văn bản báo cáo tiếng Việt và hình ảnh minh họa theo hướng **Early Fusion** (kèm thực nghiệm đối chứng *Chỉ Text* vs. *Chỉ Image* vs. *Multimodal*).

2. **Tác vụ mở rộng:** **Multi-label Classification (Task 2)** cho phép một bài nộp bật nhiều thẻ đặc điểm cùng lúc để tăng giá trị giải thích cho giảng viên.

3. **Chốt đúng 6 thuật toán chính (100% đã học trên lớp, 6 họ khác nhau):**
   1. **Decision Tree** *(Classification — `criterion='entropy'` vs. `criterion='gini'`)*
   2. **Random Forest** *(Classification & Regression)*
   3. **Ridge Regression** *(Linear Regression + L2 Regularization — multi-output)*
   4. **SVM** *(Classification — `LinearSVC` / `SVC`)*
   5. **K-Means++** *(Centroid Clustering — so sánh `init='random'` vs. `init='k-means++'`)*
   6. **DBSCAN** *(Density Clustering — $\varepsilon$, `MinPts`, phát hiện điểm nhiễu `Noise = -1`)*

   *(Mốc tham chiếu bắt buộc ở Mục 4.5: `DummyRegressor` / `DummyClassifier` — chỉ là Baseline, không tính vào 6 thuật toán chính. Không dùng `SVR` trong luồng chính. Tiền xử lý & mở rộng dữ liệu phi cấu trúc: `StandardScaler`, `PCA`, `TruncatedSVD`, `TF-IDF`, `MobileNetV2` feature extractor, `MultiOutputClassifier` / `ClassifierChain`.)*

4. **Nguyên tắc tối ưu trên laptop cá nhân (CPU) & chống Data Leakage:**
   * **Chia tập `Train / Validation / Test` trước khi trộn dữ liệu** để không rò rỉ đoạn văn/ảnh gốc giữa các tập.
   * **Cache embedding MobileNetV2 từng ảnh gốc 1 lần ra file `.npy`** để tái sử dụng nhanh khi trộn nhiều bài báo cáo giả lập, tinh chỉnh siêu tham số và demo.
   * **Mọi phép biến đổi có học tham số** (`TfidfVectorizer`, `TruncatedSVD`, `PCA`, `StandardScaler`) **chỉ được `.fit()` trên tập Train**, sau đó `.transform()` lên Validation và Test.
   * **Scale các đặc trưng thống kê trước khi ghép** với `TruncatedSVD(64)` + `PCA(64)`, và **áp dụng `StandardScaler` sau khi ghép** trước khi đưa vào **Ridge, SVM, K-Means/K-Means++, DBSCAN**.
   * Lưu đủ **14 tệp `.joblib`** (5 bộ tiền xử lý, 4 mô hình chính cho Tab 1 và 5 mô hình bổ sung giải thích 6 thuật toán ở Tab 2) bằng `joblib.dump()` để app Streamlit phản hồi tức thì; dùng `n_jobs=-1` cho Random Forest / GridSearchCV.

## 3. Thiết kế bài toán & Kiến trúc hệ thống

### 3.1. Các tác vụ (Multi-task)

> **Lưu ý học thuật:** Trong Machine Learning cổ điển (`scikit-learn`), *Multi-task* được triển khai theo hướng **biểu diễn đặc trưng đa phương thức dùng chung (Shared Multimodal Representation) kết hợp nhiều đầu ra/mục tiêu**. Trong lúc **train/thực nghiệm**, các thuật toán được so sánh để chọn ra mô hình tốt nhất; khi **chạy Demo (`app.py`)**, hệ thống trích xuất đặc trưng **1 lần**, dùng 4 mô hình vô địch cho bảng kết quả chính (Tab 1) và chạy đầy đủ 6 thuật toán giải thích trực quan ở Tab 2.

| Task | Tên nhiệm vụ | Loại bài toán | Đầu ra | Thuật toán so sánh | Lưu ý kỹ thuật quan trọng | Metrics đánh giá |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Task 1** | Dự đoán `% AI` trong văn bản & `% ảnh nghi do AI` | Multi-output Regression | 2 giá trị liên tục `0.0 – 100.0` (`pct_ai_text`, `pct_ai_image`) + `pct_ai_overall` | • Baseline: `DummyRegressor(mean)`<br>• **Ridge Regression** *(TV3)*<br>• **Random Forest Regressor** *(TV1)* | • Cả `Ridge` và `RandomForestRegressor` đều **hỗ trợ sẵn multi-output** trong `scikit-learn`.<br>• Bắt buộc **`np.clip(y_pred, 0, 100)`** trước khi đánh giá và hiển thị Demo (vì `Ridge` có thể dự đoán `< 0` hoặc `> 100`). | `MAE`, `RMSE`, $R^2$ |
| **Task 2** | Gắn thẻ dạng nghi vấn *(Mở rộng)* | **Multi-label Classification** | Vector nhị phân `[Co_van_ban_AI, Co_anh_AI, Tu_lam_goc, Tron_lan_nguoi_AI]` | • Khung: **`MultiOutputClassifier`** vs. **`ClassifierChain`**<br>• **Random Forest Classifier** *(TV1)*<br>• **SVM (`LinearSVC`)** *(TV3)* | • Với **`ClassifierChain`**, nêu rõ **thứ tự chuỗi nhãn**: `Co_van_ban_AI` → `Co_anh_AI` → `Tu_lam_goc` → `Tron_lan_nguoi_AI` (2 nhãn nguồn độc lập → 2 nhãn phái sinh) và thử thêm `order='random'`.<br>• Nhấn mạnh **`Macro-F1`** bên cạnh `Micro-F1` nếu phân bố nhãn mất cân bằng. | `Hamming Loss`, `Micro-F1`, `Macro-F1`, `Subset Accuracy` |
| **Task 3** | Phân mức độ cảnh báo cho giảng viên | Multi-class Classification | `Thấp (< 20%)` / `Trung bình (20–60%)` / `Cao (> 60%)` | • Baseline: `DummyClassifier`<br>• **Decision Tree** (`entropy` vs. `gini`) *(TV1)*<br>• **Random Forest Classifier** *(TV1)*<br>• **SVM** (Linear/RBF) *(TV3)* | • So sánh trực tiếp `criterion='entropy'` và `criterion='gini'` cho Decision Tree (rất hợp trực quan hóa cây & chạy tay Mục 3.3).<br>• Ở Mục 4.5, **so sánh phân loại trực tiếp Task 3 với cắt ngưỡng từ kết quả `% AI` của Task 1**. | `Accuracy`, `Macro-F1`, `Confusion Matrix` |
| **Task 4** | Gom nhóm phong cách bài nộp bất thường *(Bổ sung)* | Clustering (Unsupervised) | Nhãn cụm (Cluster ID) / Điểm nhiễu (`Noise = -1`) | • **K-Means++** *(so sánh `init='random'`)* *(TV2)*<br>• **DBSCAN** ($\varepsilon$, `MinPts`) *(TV2)* | • Cố định cùng `random_state` khi so sánh `init='random'` vs. `init='k-means++'`, và **thử thêm `n_init=1`** để thấy rõ lợi thế khởi tạo của K-Means++ về **SSE và số vòng hội tụ**.<br>• Chọn `k` bằng **Elbow (SSE)** & **Silhouette Score**.<br>• Chọn $\varepsilon$ cho DBSCAN bằng biểu đồ **k-distance** để phát hiện điểm nhiễu (`Noise = -1`). | `SSE (Inertia)`, `n_iter_`, `Silhouette Score`, `% Noise` (DBSCAN) |

### 3.2. Định nghĩa nhãn & công thức tổng hợp (Ground Truth sạch)

Bộ 4 nhãn **Multi-label (Task 2)** khớp 100% với quy trình trộn dữ liệu:

| Thứ tự chuỗi (`ClassifierChain`) | Nhãn nhị phân | Điều kiện bật (`= 1`) | Ý nghĩa với giảng viên |
| :---: | :--- | :--- | :--- |
| 1 | `Co_van_ban_AI` | `pct_ai_text > 0` | Bài có chứa ít nhất một đoạn văn do AI sinh ra. |
| 2 | `Co_anh_AI` | `has_image == 1` **và** `pct_ai_image > 0` | Bài có hình ảnh và chứa ít nhất một ảnh nghi do AI tạo. |
| 3 | `Tu_lam_goc` | `pct_ai_text == 0` **và** `pct_ai_image == 0` | Bài hoàn toàn không chứa nội dung AI ở cả hai phương thức. |
| 4 | `Tron_lan_nguoi_AI` | `0 < pct_ai_overall < 100` | Bài có sự pha trộn giữa nội dung người làm và nội dung AI. |

**Công thức tính `pct_ai_overall` và xử lý bài không có ảnh (*missing modality*):**

* Thêm đặc trưng cờ `has_image` (`1` nếu bài có ảnh, `0` nếu không có ảnh).
* Nếu `has_image == 1`: `pct_ai_overall = 0.7 * pct_ai_text + 0.3 * pct_ai_image`.
* Nếu `has_image == 0`: vector đặc trưng ảnh gán toàn `0`, `pct_ai_image = 0.0`, `Co_anh_AI = 0`, `pct_ai_overall = pct_ai_text` (trên giao diện `app.py` hiển thị **`Hình ảnh: N/A`** để tránh hiểu nhầm).

### 3.3. Đặc trưng đầu vào (Feature Engineering — cân bằng ~137 chiều)

* **Nhánh Text (Tiếng Việt) — ~72 chiều:**
  * `TfidfVectorizer(max_features=3000)` (word n-gram `(1, 2)`, `sublinear_tf=True`) → giảm chiều bằng `TruncatedSVD(n_components=64)` *(fit chỉ trên tập Train)*.
  * Đặc trưng thống kê hành văn tiếng Việt (~8 đặc trưng): *Burstiness* (độ lệch chuẩn độ dài câu), *CV độ dài câu*, *Type-Token Ratio (TTR)*, *Hapax Ratio* (tỷ lệ từ chỉ xuất hiện đúng 1 lần — thay cho đặc trưng đếm gạch đầu dòng vì dữ liệu trộn không chứa ký tự xuống dòng `\n`), độ dài trung bình từ và câu, mật độ từ nối/cụm từ quen thuộc của AI tiếng Việt (*"tóm lại"*, *"nhìn chung"*, *"bên cạnh đó"*, *"hơn nữa"*, *"điều này cho thấy"*, *"không thể phủ nhận"*, *"đóng vai trò quan trọng"*, ...), tỷ lệ dấu câu.
  * Tách câu bằng regex xử lý cẩn thận số thập phân và từ viết tắt (không bắt buộc cài `underthesea`/`pyvi` để tránh lỗi build trên Windows). Trong Demo `app.py`, chuẩn hóa `\n` thành khoảng trắng `" "` trước khi trích đặc trưng để khớp hoàn toàn với phân phối tập Train.

* **Nhánh Image — ~65 chiều:**
  * Dùng **MobileNetV2** pretrained (`torchvision`, chạy CPU, bỏ lớp phân loại để lấy vector `1.280` chiều/ảnh).
  * Chạy trích xuất **1 lần duy nhất cho từng ảnh gốc**, lưu cache ra `.npy`.
  * Khi ghép `5–8` ảnh thành 1 bài báo cáo giả lập, tổng hợp embedding các ảnh bằng phép gộp cố định **`[mean, std]` (`2.560` chiều; trên `app.py` khi suy luận đúng 1 ảnh thì điền `image_pca.mean_[1280:]` cho phần `std` để đồng nhất phân phối với tập huấn luyện)** để không làm "mờ" trường hợp chỉ có 1–2 ảnh AI lẫn trong nhiều ảnh thật.
  * Giảm chiều bằng `PCA(n_components=64)` *(fit chỉ trên các bài `has_image == 1` của tập Train)* + cờ `has_image` (1 chiều). *(Luôn giữ riêng biến `has_image` gốc khi ép `pct_ai_image = 0` / `Co_anh_AI = 0`, không đọc từ cột đã `StandardScaler`.)*

* **Chuẩn hóa dữ liệu 2 bước (tránh lấn át khoảng cách):**
  1. **Scale các đặc trưng thống kê trước khi ghép** với `TruncatedSVD(64)` và `PCA(64)` (do thang đo gốc khác xa nhau, ví dụ độ dài câu `15–40` vs. `TTR` `0–1`).
  2. **Áp dụng `StandardScaler` sau khi ghép** *(fit chỉ trên tập Train)* trước khi đưa vào **Ridge, SVM, K-Means/K-Means++ và DBSCAN**.

* **Trải nghiệm Demo tham khảo GPTZero (Highlight cấp độ câu bằng ML & Giải thích 6 thuật toán):**
  * **Highlight câu nghi vấn liên tục (`score_sentences_ml`):** trên Tab 1 của `app.py`, mỗi câu và cửa sổ 3 câu lân cận được chấm xác suất AI liên tục trong `[1%, 99%]` bằng tổ hợp mô hình nhánh văn bản **`0,55 × Ridge + 0,45 × LinearSVC softmax`** (65% câu hiện tại + 35% ngữ cảnh 3 câu), phân 3 mức (`Người viết < 35%`, `Trộn lẫn 35–60%`, `Nghi vấn AI >= 60%`), kèm 4 thẻ đặc trưng hành văn, bảng phân tích từng câu có bộ lọc và lưới chấm điểm từng hình ảnh.
  * **Tab 2 phân tích minh bạch cả 6 thuật toán:** đồng bộ trực tiếp mẫu từ Tab 1 qua `st.session_state`, cung cấp Sidebar bật/tắt với sơ đồ quy trình tổng hợp 5 bước và chi tiết đường đi suy luận + biểu đồ vẽ trên RAM của cả 6 thuật toán (Decision Tree, Random Forest, Ridge Regression, SVM, K-Means++, DBSCAN).

## 4. Chiến lược Dữ liệu (Dataset)

* **Nguồn dữ liệu công khai (Kaggle / Hugging Face / GitHub):**
  * **Nhánh Text (Tiếng Việt):** **`trieunh/vietnamese.human.ai.news.sets`** (Hugging Face, giấy phép Apache 2.0 — dữ liệu cặp Người vs. AI từ `sail/Sailor2-8B-Chat` & `google/gemma-3-12b-it`). Lọc sạch thành `3.994` đoạn (`1.997` cặp cân bằng 50/50, bỏ markdown/newline lệch pha, cân bằng độ dài trung vị ~680 ký tự). *(Ghi chú: bộ **ViDetect** ban đầu dự kiến dùng nhưng repo gốc `DanQuang/ViDetect-Dataset` chưa mở tải công khai — chờ email tác giả — nên trong sprint 6 ngày nhóm dùng bộ mở thay thế có chất lượng tương đương và cùng định dạng nhãn `0/1`.)*
  * **Nhánh Image:** **`2.000` ảnh cân bằng 50/50** (`images_manifest.csv`), resize về `224×224` cho MobileNetV2:
    * **`1.000` ảnh Thật (`label = 0`):** `920` ảnh tự nhiên (`human_*.jpg`) + **`80` ảnh sơ đồ/biểu đồ học thuật thật (`academic_*.png`)** để giảm lệch miền (*domain shift*) khi Demo `.docx`/`.pdf`.
    * **`1.000` ảnh AI (`label = 1`):** từ **6 mô hình sinh ảnh đa dạng** (`Midjourney`: 250, `SD 1.5`: 179, `GLIDE`: 143, `ADM`: 143, `Wukong`: 143, `VQDM`: 142).

* **Cách tạo nhãn `% AI` và `Multi-label` (Data Mixing):**
  1. **Chia tập `Train / Validation / Test` (70% / 15% / 15%) trước khi trộn** (có thể dùng `GroupShuffleSplit` nếu có metadata chủ đề) trên cả tập văn bản gốc và tập ảnh gốc.
  2. Trong **riêng từng tập** (`train`, `val`, `test`), chạy script Python trộn ngẫu nhiên các đoạn văn (4–6 đoạn) và ghép ngẫu nhiên 0 (tỷ lệ ~18%) hoặc 5–8 ảnh thành **1.500 bài báo cáo giả lập** (`1.050 / 225 / 225`).
  3. Sinh đồng thời nhãn Task 1 (`pct_ai_text`, `pct_ai_image`, `pct_ai_overall`), Task 2 (4 nhãn nhị phân ở Mục 3.2), và Task 3 (`Thấp / Trung bình / Cao`).
  4. Kiểm tra và báo cáo **phân bố từng nhãn** (nếu `Tu_lam_goc` ít hơn các nhãn khác, giải thích rõ vai trò của `Macro-F1`).

## 5. Cấu trúc thư mục Project & Thư viện

```text
ai-detector-project/
├── data/
│   ├── raw/
│   │   ├── text/                     # vi_human_ai_clean.csv (trieunh/vietnamese.human.ai.news.sets)
│   │   └── images/                   # 2.000 ảnh AI vs Human (920 tự nhiên + 80 học thuật + 1.000 AI, 224×224)
│   ├── cache/
│   │   ├── img_emb_train.npy         # Embedding MobileNetV2 từng ảnh gốc (tập Train)
│   │   ├── img_emb_val.npy           # Embedding MobileNetV2 từng ảnh gốc (tập Val)
│   │   └── img_emb_test.npy          # Embedding MobileNetV2 từng ảnh gốc (tập Test)
│   └── processed/
│       ├── reports_train.csv         # Bài báo cáo giả lập + nhãn (sau chia & trộn)
│       ├── reports_val.csv
│       ├── reports_test.csv
│       ├── features_train.npz        # Đặc trưng liên tục (đã scale trước & sau ghép)
│       ├── features_val.npz
│       └── features_test.npz
├── models/                           # 14 tệp .joblib (5 preprocessor, 4 best_task1..4, 5 mô hình bổ sung cho Tab 2)
├── notebooks/
│   ├── 01_prepare_data.ipynb         # TV3: Chia Train/Val/Test trước, trộn dữ liệu & sinh nhãn
│   ├── 02a_text_features.ipynb       # TV1: TF-IDF + thống kê TV + TruncatedSVD(64) (fit Train)
│   ├── 02b_image_features.ipynb      # TV2: MobileNetV2 cache .npy + PCA(64) (fit Train) + has_image
│   ├── 02c_fuse_features.ipynb       # TV3: Ghép theo report_id + StandardScaler (fit Train)
│   ├── 03_1_decision_tree.ipynb      # TV1: Decision Tree (entropy vs. gini)
│   ├── 03_2_random_forest.ipynb      # TV1: Random Forest (Task 1, 2, 3)
│   ├── 03_3_kmeans_plus_plus.ipynb   # TV2: K-Means++ (vs. random, n_init=1, Elbow/Silhouette)
│   ├── 03_4_dbscan.ipynb             # TV2: DBSCAN (k-distance, eps, Noise = -1)
│   ├── 03_5_ridge_regression.ipynb   # TV3: Ridge Regression (Task 1 + np.clip 0-100)
│   ├── 03_6_svm.ipynb                # TV3: SVM (Task 2 MultiOutput/Chain & Task 3)
│   └── 04_evaluation_summary.ipynb   # TV3: Baseline Dummy*, Ablation, Task 3 vs ngưỡng & chốt model
├── src/
│   ├── config.py                     # Hằng số & đường dẫn dùng chung
│   └── text_utils.py                 # TV1: Hàm tách câu & thống kê tiếng Việt (dùng chung cho app.py)
├── results/                          # CSV metric chuẩn 9 cột
├── figures/                          # 20 biểu đồ/ảnh .png và 3 sơ đồ .drawio cho Chương 3–4
├── docs/                             # SETUP.md, DATA_CONTRACT.md, RUN_DEMO.md, project_specification.md, sequence_diagram.jpg, báo cáo cuối kỳ (.docx, .pdf)
├── app.py                            # TV1: Ứng dụng Demo Streamlit 2 tab (text, .docx/.pdf/.txt, ảnh)
└── requirements.txt                  # Danh sách thư viện (Python >= 3.12)
```

### Thư viện Python cần thiết

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

*(Dùng PyTorch bản CPU gọn nhẹ cho **MobileNetV2**; `python-docx` và `pymupdf` dùng để tách chữ và ảnh từ file `.docx` / `.pdf` trong giao diện Demo).*

## 6. Phân công công việc (3 thành viên × 2 thuật toán chính — KHÔNG chồng chéo)

> **Nguyên tắc Single Owner:** Mỗi file code, mỗi thuật toán, mỗi file `.joblib` và mỗi mục báo cáo chỉ có **đúng 1 người chịu trách nhiệm chính**. Trước khi làm bất kỳ Issue nào, cả 3 thành viên phải hoàn thành **Bước 0** tại `docs/SETUP.md`.

| Thành viên | 2 thuật toán chính phụ trách | Phần Code sở hữu (duy nhất) | Phần Báo cáo sở hữu (duy nhất) |
| :--- | :--- | :--- | :--- |
| **TV1 — Đoàn Thanh Liêm** *(24110270, Nhóm trưởng)* | 1. **Decision Tree** (`entropy` vs. `gini`)<br>2. **Random Forest** (Cls & Reg) | • `#1`: Tạo Google Drive chung & tải dữ liệu văn bản (`vi_human_ai_clean.csv`).<br>• `#4` (`src/text_utils.py`, `02a_text_features.ipynb`): `TF-IDF` + thống kê TV + **fit `TruncatedSVD(64)` & `text_stat_scaler` chỉ trên Train** → xuất `text_features_*.npz` + 3 file `text_*.joblib`.<br>• `#7` (`03_1_decision_tree.ipynb`, `03_2_random_forest.ipynb`): Train **DT** (Task 3) & **RF** (Task 1–3) → `results/decision_tree_metrics.csv`, `results/random_forest_metrics.csv` + `cand_tv1_*.joblib`.<br>• `#10` (`app.py`): Demo Streamlit 2 tab (kèm `np.clip`, `N/A`, highlight từng câu bằng ML & trực quan 6 thuật toán). | **Chương 1**, **Mục 2.2–2.3** (phần DT & RF), **Mục 3.1** (kiến trúc tổng thể & sơ đồ), **Mục 4.1**, **Mục 4.6** (Demo), **Chương 5**, ghép & rà soát toàn bộ báo cáo. |
| **TV2 — Âu Quốc Khánh** *(24110246)* | 3. **K-Means++** *(vs. `init='random'`)*<br>4. **DBSCAN** ($\varepsilon$, `MinPts`) | • `#2`: Tải & lọc **2.000 ảnh** AI vs. Human (`data/raw/images/` + `images_manifest.csv`).<br>• `#5` (`02b_image_features.ipynb`): Cache embedding **MobileNetV2** (`.npy`) + gộp vector + **fit `PCA(64)` chỉ trên Train có ảnh** + `has_image` → xuất `image_features_*.npz` + `image_pca.joblib`.<br>• `#8` (`03_3_kmeans_plus_plus.ipynb`, `03_4_dbscan.ipynb`): Train **K-Means++** (`n_init=1/10`, Elbow/Silhouette) & **DBSCAN** (`k-distance`, `Noise = -1`) → `results/kmeans_metrics.csv`, `results/dbscan_metrics.csv` + **`models/best_task4.joblib`**, **`models/dbscan_detector.joblib`**. | **Mục 2.1–2.2** (Early Fusion, MobileNetV2, PCA, K-Means++, DBSCAN), **Mục 3.2** (các bước & flowchart), **Mục 3.3** *(Chạy tay — Manual Execution)*, **Mục 4.3 & 4.4** *(phần Clustering)*. |
| **TV3 — Lê Trung Đông** *(24110201)* | 5. **Ridge Regression**<br>6. **SVM** (`LinearSVC` / `SVC`) | • `#3` (`01_prepare_data.ipynb`): Chia `Train/Val/Test` **trước khi trộn** cho cả Text & Image → xuất `reports_train/val/test.csv`.<br>• `#6` (`02c_fuse_features.ipynb`): Ghép nhánh Text + Image theo `report_id` + **fit `StandardScaler` sau ghép chỉ trên Train** → xuất `features_train/val/test.npz` + `final_scaler.joblib`.<br>• `#9` (`03_5_ridge_regression.ipynb`, `03_6_svm.ipynb`, `04_evaluation_summary.ipynb`): Train **Ridge** (Task 1 + `np.clip`), **SVM** (Task 2 `MultiOutput`/`Chain`, Task 3), **Baseline (`Dummy*`)**, **Ablation**, đối chứng *Task 3 trực tiếp vs. cắt ngưỡng Task 1* → `results/ridge_metrics.csv`, `results/svm_metrics.csv`, `summary_all_metrics.csv`, chốt **`models/best_task1..3.joblib`** (và *chỉ verify load* `best_task4.joblib` của TV2). | **Mục 2.2–2.3** (phần Ridge & SVM), **Mục 3.4** (Pseudocode Training & Inference), **Mục 4.2**, **Mục 4.3 & 4.4** *(Supervised)*, **Mục 4.5 & 4.7** *(so sánh tổng hợp & thảo luận)*. |

### Checklist rà soát & thẩm định chéo trước khi bảo vệ

* **Ranh giới pipeline rõ ràng:** TV1 xuất nhánh Text (`TruncatedSVD(64)` + thống kê đã scale, fit trên Train) → TV2 xuất nhánh Image (`PCA(64)` của `[mean, std]` fit trên bài có ảnh + `has_image`) → TV3 ghép 3 file `features_train/val/test.npz` và fit `StandardScaler` sau ghép chỉ trên Train.
* **Phạm vi sprint 6 ngày (29/12–03/01):** chỉ chạy **6 thuật toán chính + Baseline (`DummyRegressor` / `DummyClassifier`)** trong `03_1..03_6` và `04_evaluation_summary.ipynb`; **tạm bỏ** các mô hình phụ tùy chọn (`KNN`, `Softmax`, `BernoulliNB`) để kịp bảo vệ ngày `04/01/2027`.
* **Giới hạn dữ liệu giả lập cần nêu ở Chương 1 & 4.7:** trộn ngẫu nhiên 4–6 đoạn văn tạo nhãn `% AI` có tính rời rạc (VD với 4 đoạn chỉ có `0/25/50/75/100%`). Khi đánh giá Task 1 (`pct_ai_image`), luôn báo cáo thêm metric **riêng trên nhóm bài `has_image == 1`**.
* **Thẩm định chéo cả 3 thành viên:** Dù mỗi bạn làm sâu 2 thuật toán chính, cả nhóm đều phải nắm vững **Multi-task & Multimodalities (Early Fusion 137D)**, tác vụ mở rộng Task 2 (`MultiOutputClassifier` vs. `ClassifierChain`, `Macro-F1`), **bài Chạy tay đủ 6 thuật toán (Mục 3.3)** và **luồng suy luận 6 thuật toán trên Demo `app.py`** để trả lời trôi chảy khi giảng viên hỏi chéo.

## 7. Cấu trúc Báo cáo cuối kỳ (theo `TEMPLATE BÁO CÁO CUỐI KỲ.pdf`)

* **Trang bìa:** Theo mẫu chung của trường/khoa.
* **CHƯƠNG 1. GIỚI THIỆU BÀI TOÁN:** Bối cảnh giảng viên chấm bài cuối kỳ, đầu vào đa phương thức (Multimodalities: Text tiếng Việt + Image), đầu ra đa nhiệm (Multi-task kèm Task 2 đa nhãn mở rộng), mục tiêu, điều kiện & giới hạn (*human-in-the-loop*, lệch miền dữ liệu ảnh sơ đồ/biểu đồ, mất cân bằng nhãn, không tự động kết tội).
* **CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH LIÊN QUAN:**
  * `2.1.` Kiến thức nền tảng (Multimodalities Early Fusion, Multi-task trên biểu diễn dùng chung, TF-IDF, Burstiness, MobileNetV2 Feature Extractor, TruncatedSVD/PCA, StandardScaler).
  * `2.2.` **6 thuật toán chính** (Decision Tree `entropy`/`gini`, Random Forest, Ridge Regression, SVM, K-Means/K-Means++, DBSCAN).
  * `2.3.` Lựa chọn mô hình và giải thích lý do phù hợp với đề tài & cấu hình CPU laptop.
* **CHƯƠNG 3. MÔ HÌNH TRIỂN KHAI / ĐỀ XUẤT *(Chương trọng tâm)*:**
  * `3.1.` Kiến trúc tổng thể (sơ đồ 4 khối chức năng: Đầu vào → Trích xuất & Hợp nhất 137D → Mô hình đa nhiệm 6 thuật toán → Đầu ra & Demo 2 tab).
  * `3.2.` Các bước triển khai (lưu đồ 2 giai đoạn Offline Training chống Data Leakage & Live CPU Inference trong `app.py`).
  * `3.3.` Minh họa hoạt động của mô hình (**Chạy tay — Manual Execution** cho đủ **6 thuật toán** theo từng bước trên lớp).
  * `3.4.` Thuật toán (Pseudocode cho Training & Inference).
* **CHƯƠNG 4. THỰC NGHIỆM, DEMO SẢN PHẨM VÀ ĐÁNH GIÁ:**
  * `4.1.` Dữ liệu thực nghiệm (nguồn `trieunh/vietnamese.human.ai.news.sets` 3.994 đoạn từ `Sailor2-8B` & `Gemma-3-12B` + 2.000 ảnh gồm 920 ảnh tự nhiên, 80 ảnh học thuật & 1.000 ảnh AI từ 6 bộ sinh; quy mô 1.500 báo cáo giả lập `1.050/225/225`; tiền xử lý sạch markdown/newline, xử lý dữ liệu thiếu 18% `has_image = 0`, lọc nhiễu icon `< 64 px`, chia tập theo `pair_id` trước khi trộn và thống kê phân bố nhãn thực tế với `Tu_lam_goc ~11%`).
  * `4.2.` Cấu hình mô hình & môi trường (tham số, siêu tham số, thứ tự chuỗi `ClassifierChain`, `random_state` & `n_init`, cấu hình laptop CPU/RAM, thời gian trích xuất & train).
  * `4.3.` Phương pháp đánh giá (giải thích ý nghĩa từng metric, nhấn mạnh lý do dùng `Macro-F1` khi lệch nhãn).
  * `4.4.` Kết quả thực nghiệm (bảng, biểu đồ, Confusion Matrix, Elbow/Silhouette, `k-distance` DBSCAN, so sánh tốc độ hội tụ K-Means vs. K-Means++ ở `n_init=1`).
  * `4.5.` Phân tích và so sánh (so với **Dummy/Majority Baseline**; Ablation *chỉ Text* vs. *chỉ Image* vs. *Multimodal*; `MultiOutputClassifier` vs. `ClassifierChain`; Decision Tree `entropy` vs. `gini`; **Task 3 phân loại trực tiếp** vs. **cắt ngưỡng từ Task 1**; và `4.5.4` đánh giá khả năng tổng quát hóa Val vs. Test và độ tin cậy mô hình).
  * `4.6.` Demo sản phẩm và đánh giá sau Demo (giao diện 2 tab `app.py`, chạy thử thực tế trên 4 kịch bản, độ trễ CPU `80–150 ms`, tính ổn định và hạn chế ghi nhận qua Demo).
  * `4.7.` Thảo luận kết quả (ưu/nhược điểm từng mô hình, nguyên nhân trường hợp tốt/chưa tốt, khả năng áp dụng thực tế và giá trị đóng góp).
* **CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN:** Kết quả đã triển khai & mức độ hoàn thành mục tiêu, hạn chế còn tồn tại, và hướng cải tiến trong tương lai (mở rộng tập tiểu luận tiếng Việt thật + ảnh UML/biểu đồ, hậu kiểm ràng buộc loại trừ giữa `Tu_lam_goc` với nhóm nhãn AI, thử nghiệm PhoBERT lượng tử hóa INT8 trên CPU, chấm hàng loạt từ LMS/Active Learning).
* **REFERENCES & APPENDIX:** Tài liệu tham khảo (kể cả tham khảo sản phẩm thực tế **GPTZero** — `https://gptzero.me/` — về *human-in-the-loop*, *burstiness*, *perplexity* và highlight cấp độ câu), source code, link GitHub, hướng dẫn cài đặt & chạy, phân công 3 thành viên.

## 8. Ghi chú triển khai theo 4 chặng (bám đúng 11 notebook & lịch 29/12–04/01)

1. **M1 (29/12) — Dữ liệu:** `#1` (TV1 tải `vi_human_ai_clean.csv` từ `trieunh/vietnamese.human.ai.news.sets`, tạo Drive chung), `#2` (TV2 tải & lọc **2.000 ảnh** gồm 80 ảnh học thuật thật), `#3` (TV3 viết `01_prepare_data.ipynb`: chia `Train/Val/Test` **trước khi trộn**, sinh 1.500 báo cáo giả lập gồm ~18% `has_image = 0`, xuất `reports_*.csv` & phân bố nhãn).
2. **M2 (30/12) — Đặc trưng & Fusion:** `#4` (TV1 viết `src/text_utils.py` + `02a_text_features.ipynb`), `#5` (TV2 viết `02b_image_features.ipynb`: cache **MobileNetV2** `.npy`, gộp cố định **`[mean, std]`**, `PCA(64)` fit trên bài có ảnh tập Train), `#6` (TV3 viết `02c_fuse_features.ipynb`: ghép theo `report_id`, `StandardScaler` sau ghép fit Train → `features_*.npz`).
3. **M3 (31/12) — Train 6 thuật toán & Đánh giá (1 thuật toán = 1 file):** `#7` (TV1: `03_1_decision_tree.ipynb`, `03_2_random_forest.ipynb`), `#8` (TV2: `03_3_kmeans_plus_plus.ipynb` → `best_task4.joblib`, `03_4_dbscan.ipynb` → `dbscan_detector.joblib`), `#9` (TV3: `03_5_ridge_regression.ipynb`, `03_6_svm.ipynb`, `04_evaluation_summary.ipynb` kèm `Dummy*`, `np.clip(0, 100)`, metric `pct_ai_image` riêng trên `has_image == 1`, Ablation, Task 3 vs. ngưỡng Task 1; **chọn siêu tham số & model chỉ trên `val`**, chốt `best_task1..3.joblib` & verify `best_task4.joblib`).
4. **M4 (01/01) — Demo & Báo cáo (02/01–03/01):** `#10` (TV1: `app.py` 2 tab nạp đủ 14 tệp `.joblib`, `np.clip(0, 100)`, `Hình ảnh: N/A` khi `has_image=0`, highlight xác suất AI từng câu bằng ML và giải thích 6 thuật toán ở Tab 2; chạy có mạng 1 lần cache weights `MobileNetV2`), `#11` (TV2: Chạy tay 3.3, 3.2, 4.3, 4.4.2), `#12` (TV3: Pseudocode 3.4, 4.2, 4.3, 4.4.1, 4.5 & 4.7), `#13` (TV1 viết Ch.1, 4.1, 4.6 Demo, Ch.5; cả nhóm đóng băng code, ghép báo cáo, thẩm định chéo → bảo vệ **04/01/2027**).
