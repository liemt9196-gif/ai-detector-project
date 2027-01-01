# AGENTS.md — Ràng buộc & Quy tắc bắt buộc của Project

File này là **nguồn quy tắc duy nhất (Single Source of Truth)** cho cả **3 thành viên (TV1, TV2, TV3)** và mọi **AI coding assistant** khi làm việc trong repo `ai-detector-project`.

---

## 1. Thứ tự bắt đầu bắt buộc
1. Mọi thành viên phải hoàn thành **Bước 0 tại `docs/SETUP.md`** trước khi làm bất kỳ Issue nào (`#1–#13`).
2. Luôn đọc `src/config.py` và `docs/DATA_CONTRACT.md` trước khi tạo/sửa file dữ liệu, đặc trưng, kết quả hoặc model.
3. Tiến độ: **Code & Demo trước (29/12–01/01)** → **Báo cáo sau (02/01–03/01)** → **Bảo vệ 04/01/2027**.

---

## 2. Quy tắc sở hữu Single Owner (KHÔNG đè, KHÔNG trùng việc)

| Thành viên | File & tài sản sở hữu DUY NHẤT | 2 thuật toán chính |
| :--- | :--- | :--- |
| **TV1** *(Lead)* | `#1` (`data/raw/text/`, Drive chung), `#4` (`src/text_utils.py`, `02a_text_features.ipynb`, `text_features_*.npz`, `text_*.joblib`), `#7` (`03_1_decision_tree.ipynb`, `03_2_random_forest.ipynb`, `decision_tree_metrics.csv`, `random_forest_metrics.csv`, `cand_tv1_*.joblib`), `#10` (`app.py`), `#13` (Ch.1, 2.2–2.3 DT/RF, 3.1, 4.1, 4.6 Demo, Ch.5, ghép báo cáo) | **Decision Tree** (`entropy`/`gini`) & **Random Forest** (Cls & Reg) |
| **TV2** | `#2` (`data/raw/images/`, `images_manifest.csv`), `#5` (`02b_image_features.ipynb`, `img_emb_*.npy`, `img_index_*.csv`, `image_features_*.npz`, `image_pca.joblib`), `#8` (`03_3_kmeans_plus_plus.ipynb`, `03_4_dbscan.ipynb`, `kmeans_metrics.csv`, `dbscan_metrics.csv`, **`best_task4.joblib`**, **`dbscan_detector.joblib`**), `#11` (Mục 2.1–2.2 ảnh/Cluster, 3.2, 3.3, 4.3, 4.4.2) | **K-Means++** *(vs. `random`)* & **DBSCAN** |
| **TV3** | `#3` (`01_prepare_data.ipynb`, `reports_*.csv`, `label_distribution.png`), `#6` (`02c_fuse_features.ipynb`, `features_*.npz`, `final_scaler.joblib`), `#9` (`03_5_ridge_regression.ipynb`, `03_6_svm.ipynb`, `04_evaluation_summary.ipynb`, `ridge_metrics.csv`, `svm_metrics.csv`, `summary_all_metrics.csv`, `cand_tv3_*.joblib`, **`best_task1..3.joblib`**, *chỉ verify* `best_task4.joblib`), `#12` (Mục 2.2–2.3 Ridge/SVM, 3.4, 4.2, 4.3, 4.4.1, 4.5, 4.7) | **Ridge Regression** & **SVM** (`LinearSVC` / `SVC`) *(+ Baseline `Dummy*`)* |

* **KHÔNG** sửa file notebook/code/CSV thuộc sở hữu của thành viên khác.
* **KHÔNG** sửa `RANDOM_STATE = 42`, `TASK2_LABELS` trong `src/config.py`, hoặc khóa chính `report_id` trong `reports_*.csv` khi chưa có sự đồng thuận của cả nhóm.
* Mọi thay đổi code đều đi qua nhánh riêng (`tvX-ten-viec`) và **Pull Request ghi `Closes #<số_issue>`** để TV1 duyệt & merge (không push thẳng code tính năng lên `main`).

---

## 3. Ràng buộc kỹ thuật bắt buộc (Chống lỗi & Data Leakage)

1. **Chia tập TRƯỚC khi trộn:** trong `01_prepare_data.ipynb`, chia `Train / Val / Test` (`70/15/15`) trên cả văn bản gốc và ảnh gốc **trước khi** ghép thành bài báo cáo giả lập (`assert` giao nhau giữa 3 split = 0).
2. **Fit CHỈ trên tập `train`:** `TfidfVectorizer`, `TruncatedSVD(64)`, `text_stat_scaler`, `PCA(64)` *(chỉ fit trên bài `has_image == 1`)*, và `final_scaler` **tuyệt đối không `.fit()` trên `val` hoặc `test`**.
3. **Scale 2 bước:** scale 8 đặc trưng thống kê tiếng Việt trước khi ghép với `SVD(64)`, và áp dụng `StandardScaler` (`final_scaler`) **sau khi ghép** `[X_text, X_image]` -> `(n, 137)`.
4. **Hợp đồng dữ liệu (`docs/DATA_CONTRACT.md`):**
   * Mọi CSV dùng `encoding="utf-8-sig", index=False`.
   * Mọi mảng đặc trưng `float32`, không `NaN`/`Inf`, căn chỉnh 100% theo `report_id`.
   * `results/*.csv` bắt buộc đúng 9 cột: `member,task,model,variant,split,metric,value,train_time_s,notes`.
5. **Quy tắc riêng từng Task:**
   * **Task 1 (Regression):** `Ridge` và `RF` hỗ trợ sẵn multi-output; **bắt buộc `np.clip(y_pred, 0, 100)`** trước khi tính metric và hiển thị Demo; báo cáo thêm metric `pct_ai_image` **riêng trên tập `has_image == 1`** (tránh điểm đẹp ảo nhờ bài thiếu ảnh `= 0`). *(Không dùng `SVR` trong luồng chính.)*
   * **Task 2 (Multi-label):** đúng thứ tự `config.TASK2_LABELS` = `["Co_van_ban_AI", "Co_anh_AI", "Tu_lam_goc", "Tron_lan_nguoi_AI"]`; `ClassifierChain` chạy cả `order=[0, 1, 2, 3]` và `order="random"`; nhấn mạnh **`Macro-F1`** bên cạnh `Micro-F1`, `Hamming Loss`, `Subset Accuracy`.
   * **Task 3 (Multi-class):** Decision Tree so sánh `criterion="entropy"` vs. `"gini"`; có đối chứng phân loại trực tiếp vs. cắt ngưỡng `<20 / 20–60 / >60` từ Task 1.
   * **Task 4 (Clustering):** cố định `random_state = 42`; so sánh `init="random"` vs. `init="k-means++"` cả ở **`n_init=1`** (`SSE`, `n_iter_`); DBSCAN chọn `eps` bằng biểu đồ `k-distance`.
6. **Chống rò rỉ khi chọn mô hình:** siêu tham số và mô hình vô địch **CHỈ chọn dựa trên tập `val`**; tập `test` chỉ dùng đúng 1 lần cuối cùng để báo cáo kết quả.
7. **Phép gộp ảnh cố định & xử lý bài không có ảnh (`has_image = 0`):** MobileNetV2 gộp cố định **`[mean, std]` (`2.560` chiều)**; khi `has_image = 0`, 64 chiều PCA = `0.0`, cột cuối = `0.0`, `pct_ai_image = 0.0`, `Co_anh_AI = 0`, `pct_ai_overall = pct_ai_text`. Luôn đọc cờ **`has_image` gốc** (KHÔNG đọc `X_scaled[:, 136]`). Trên `app.py` hiển thị **`Hình ảnh: N/A`**.
8. **Lọc ảnh rác & Demo offline:** trong `app.py`, bỏ qua ảnh có rộng hoặc cao `< 64 px` (`config.MIN_IMG_SIZE`), chạy có mạng ít nhất 1 lần trước ngày 04/01 để cache weights `MobileNetV2` (~14 MB), nạp đủ **14 tệp `.joblib`** (5 bộ tiền xử lý, 4 mô hình chính `best_task1..4.joblib` cho Tab 1 và 5 mô hình bổ sung giải thích đủ 6 thuật toán ở Tab 2), thêm highlight câu nghi vấn bằng mô hình ML và định vị *human-in-the-loop* (không tự động kết tội).

---

## 4. Quy tắc GitHub & Google Drive

* **GitHub chứa code, tài liệu `.md`, báo cáo cuối kỳ (`docs/BAO_CAO_CUOI_KY_AI_SCREEN.{docx,pdf}`), `docs/sequence_diagram.jpg`, `results/*.csv`, `figures/*.{png,drawio}` và `.streamlit/config.toml`.**
* **TUYỆT ĐỐI KHÔNG commit** file trong `data/`, `*.npy`, `*.npz`, `models/*.joblib`, `.env`, hoặc secrets (đã chặn trong `.gitignore`). Chia sẻ các file nặng qua **Google Drive chung** theo đúng 4 đợt bàn giao.
* **Không bịa số liệu báo cáo:** mọi con số ở Chương 4 phải lấy nguyên gốc từ `results/summary_all_metrics.csv`.

---

## 5. Quy tắc phong cách code (bắt buộc cho cả 3 thành viên & AI)

Viết tự nhiên như sinh viên làm đồ án Học máy:
1. Code đơn giản, dễ đọc, ưu tiên viết thẳng trong cell của Jupyter Notebook; chỉ tách hàm khi thật sự dùng lặp lại nhiều lần.
2. Không lạm dụng type hints phức tạp, không viết class/abstraction thừa, không viết docstring dài dòng kiểu thư viện công nghiệp.
3. Không chèn emoji vào lệnh `print()` hay comment; không bọc `try/except` tràn lan ở những bước chắc chắn chạy được.
4. Comment ngắn gọn bằng tiếng Việt tự nhiên, chỉ giải thích *tại sao* làm bước đó (VD: `# chỉ fit trên train để tránh leakage`), không comment lặp lại những dòng quá hiển nhiên như `# import thư viện`.
5. Đặt tên biến gần gũi, dễ nhớ và nhất quán (`X_train`, `X_val`, `y_pred`, `df_reports`, `clf_rf`, `model_ridge`...).
6. In kết quả kiểm tra vừa đủ (`shape`, vài dòng đầu, bảng metric gọn), tránh log trang trí rườm rà (như `"===="` dài hàng chục ký tự).
