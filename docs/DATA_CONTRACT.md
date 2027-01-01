# Hợp đồng dữ liệu & file bàn giao (`DATA_CONTRACT.md`)

Tài liệu này chốt cứng **tên file, tên cột, key mảng `.npz`, shape và mã hóa** để TV1, TV2 và TV3 ghép code khớp 100% mà không phải sửa tay.

Mọi hằng số (`RANDOM_STATE = 42`, `TASK2_LABELS`, đường dẫn) lấy từ [src/config.py](../src/config.py).

---

## 1. Quy tắc chung

* **Mã hóa file `.csv`:** luôn dùng `encoding="utf-8-sig"` và `index=False` (tránh lỗi font tiếng Việt trên Windows/Excel).
* **Khóa chính:** `report_id` dạng chuỗi chuẩn hóa, ví dụ `TR_0001`, `VA_0001`, `TE_0001`. **Không ai tự ý đổi thứ tự hoặc sinh lại `report_id`** sau khi M1 chốt xong.
* **Kiểu dữ liệu mảng đặc trưng:** `float32`; mảng nhãn phân loại: `int64` (hoặc `int32`).
* **Tránh Data Leakage:** `TfidfVectorizer`, `TruncatedSVD`, `PCA`, `text_stat_scaler`, và `final_scaler` **CHỈ `.fit()` trên tập `train`**, sau đó `.transform()` lên `val` và `test`.

### 1.1. Nguồn dữ liệu thô đầu vào (M1)

* **Nhánh Text (`#1`):** `data/raw/text/vi_human_ai_clean.csv` (trích sạch `3.994` đoạn = `1.997` cặp cân bằng Người vs. AI từ bộ công khai `trieunh/vietnamese.human.ai.news.sets`, Apache 2.0; 4 cột: `text`, `label`, `source_model` với các giá trị `'human'`, `'sailor2_8b'`, `'gemma3_12b'`, và `pair_id`). **Lưu ý chống rò rỉ ở `#3`:** chia `Train/Val/Test` theo **`pair_id`** (`GroupShuffleSplit`) để 2 bản Người & AI của cùng 1 bài báo luôn nằm cùng 1 split.
* **Nhánh Image (`#2`):** `data/raw/images/images_manifest.csv` (`2.000` ảnh cân bằng với đường dẫn tương đối theo tiền tố `human/` và `ai/`: `920` `human/human_*.jpg` + `80` `human/academic_*.png` + `1.000` `ai/ai_*.jpg` từ 6 bộ sinh `Midjourney/SD1.5/GLIDE/ADM/Wukong/VQDM`).

## 2. `reports_{train,val,test}.csv` (TV3 xuất ở M1 — `#3`)

Lưu tại `data/processed/` (chia sẻ qua Google Drive).

| Cột | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `report_id` | `str` | Khóa chính duy nhất (`TR_0001`, `VA_0001`, `TE_0001`, ...) |
| `split` | `str` | `"train"`, `"val"`, hoặc `"test"` |
| `text` | `str` | Văn bản tiếng Việt đã trộn từ 4–6 đoạn gốc |
| `image_paths` | `str` | Danh sách đường dẫn ảnh tương đối (từ `data/raw/images/`), phân cách bằng `;` (để chuỗi rỗng `""` nếu không có ảnh) |
| `has_image` | `int` | `1` nếu có ít nhất 1 ảnh, `0` nếu bài không có ảnh |
| `pct_ai_text` | `float` | `0.0 – 100.0` (tỷ lệ `%` đoạn văn AI trong bài) |
| `pct_ai_image` | `float` | `0.0 – 100.0` (`0.0` nếu `has_image == 0`) |
| `pct_ai_overall` | `float` | `0.7 * pct_ai_text + 0.3 * pct_ai_image` nếu `has_image == 1`, else `pct_ai_text` |
| `Co_van_ban_AI` | `int` | `1` nếu `pct_ai_text > 0`, else `0` |
| `Co_anh_AI` | `int` | `1` nếu `has_image == 1` và `pct_ai_image > 0`, else `0` |
| `Tu_lam_goc` | `int` | `1` nếu `pct_ai_text == 0` và `pct_ai_image == 0`, else `0` |
| `Tron_lan_nguoi_AI` | `int` | `1` nếu `0 < pct_ai_overall < 100`, else `0` |
| `alert_level` | `int` | `0 = Thap (< 20%)`, `1 = Trung binh (20–60%)`, `2 = Cao (> 60%)` |

---

## 3. Đặc trưng trung gian từng nhánh (M2 — `#4`, `#5`)

### 3.1. Nhánh Text — `text_features_{train,val,test}.npz` (TV1 xuất ở `#4`)

Lưu tại `data/processed/` (Google Drive).

| Key | Shape | Dtype | Mô tả |
| :--- | :--- | :--- | :--- |
| `report_id` | `(n,)` | `str` | Khớp đúng thứ tự dòng của `reports_*.csv` |
| `X_text` | `(n, 72)` | `float32` | `TruncatedSVD(64)` + `8` đặc trưng thống kê hành văn tiếng Việt **đã scale** (`fit` chỉ trên Train) |

*(Tùy chọn kèm `text_feature_names` shape `(72,)` để dễ vẽ Feature Importance cho Random Forest / Ridge.)*

### 3.2. Cache embedding từng ảnh gốc — `img_emb_{train,val,test}.npy` (TV2 xuất ở `#5`)

* Lưu tại `data/cache/` (Google Drive): vector MobileNetV2 `1.280` chiều/ảnh + file index `img_index_{train,val,test}.csv` gồm 2 cột: `image_path,row_idx` (để ánh xạ chính xác từng ảnh tới dòng trong file `.npy`).

### 3.3. Nhánh Image — `image_features_{train,val,test}.npz` (TV2 xuất ở `#5`)

Lưu tại `data/processed/` (Google Drive).

| Key | Shape | Dtype | Mô tả |
| :--- | :--- | :--- | :--- |
| `report_id` | `(n,)` | `str` | Khớp đúng thứ tự dòng của `reports_*.csv` |
| `X_image` | `(n, 65)` | `float32` | `PCA(64)` của embedding gộp cố định **`[mean, std]` (`2.560` chiều; toàn `0` nếu `has_image == 0`; khi suy luận 1 ảnh đơn lẻ trên `app.py` dùng `image_pca.mean_[1280:]` cho phần `std` để đồng nhất phân phối)** + **cột cuối cùng là `has_image`** (`0.0` hoặc `1.0`) |

*(Kèm khóa tùy chọn `image_feature_names` shape `(65,)` lưu tên 64 thành phần PCA và cờ `has_image`.)*

---

## 4. Đặc trưng hợp nhất cuối cùng — `features_{train,val,test}.npz` (TV3 xuất ở `#6`)

Lưu tại `data/processed/` (Google Drive). Đã khớp 100% `report_id` và **đã `StandardScaler` sau khi ghép** (`fit` chỉ trên Train).

| Key | Shape | Dtype | Mô tả |
| :--- | :--- | :--- | :--- |
| `report_id` | `(n,)` | `str` | Khóa chính |
| `X_scaled` | `(n, 137)` | `float32` | Vector đa phương thức hợp nhất (dùng cho cả 4 Task) |
| `X_text_scaled` | `(n, 72)` | `float32` | Chỉ nhánh Text (dùng cho Ablation Study) |
| `X_image_scaled` | `(n, 65)` | `float32` | Chỉ nhánh Image (dùng cho Ablation Study) |
| `y_task1` | `(n, 2)` | `float32` | `[pct_ai_text, pct_ai_image]` |
| `y_task2` | `(n, 4)` | `int64` | Đúng thứ tự `config.TASK2_LABELS`: `[Co_van_ban_AI, Co_anh_AI, Tu_lam_goc, Tron_lan_nguoi_AI]` |
| `y_task3` | `(n,)` | `int64` | `0 = Thap`, `1 = Trung binh`, `2 = Cao` |
| `has_image` | `(n,)` | `int64` | Cờ `0` hoặc `1` gốc *(dùng biến này để ép `pct_ai_image = 0` / `Co_anh_AI = 0`, KHÔNG đọc từ `X_scaled[:, 136]` vì cột đó đã bị `StandardScaler` biến đổi)* |

---

## 5. File kết quả đánh giá — `results/*.csv` (commit lên GitHub!)

* TV1 xuất: `results/decision_tree_metrics.csv`, `results/random_forest_metrics.csv`
* TV2 xuất: `results/kmeans_metrics.csv`, `results/dbscan_metrics.csv`
* TV3 xuất: `results/ridge_metrics.csv`, `results/svm_metrics.csv` và tổng hợp `results/summary_all_metrics.csv` *(từ tất cả `results/*_metrics.csv`)*

Schema chuẩn cho **tất cả** file CSV trong `results/`:

```text
member,task,model,variant,split,metric,value,train_time_s,notes
```

Ví dụ:

```text
tv1,task3,DecisionTree,entropy,test,macro_f1,0.8421,0.12,max_depth=10
tv3,task1,Ridge,alpha=1.0_clipped,test,mae,8.35,0.03,np.clip(0-100)
tv2,task4,KMeans++,n_init=1_k=3,train,silhouette,0.2940,0.45,n_iter=9
```

---

## 6. Danh sách 14 tệp mô hình & preprocessor bàn giao cho `app.py` (Google Drive `models/`)

Khớp với `PREPROCESSOR_PATHS`, `BEST_MODEL_PATHS` và `EXTRA_MODEL_PATHS` trong [src/config.py](../src/config.py) và luồng nạp đầy đủ 14 tệp của [app.py](../app.py):

**5 bộ tiền xử lý (fit chỉ trên tập Train):**
* `models/text_vectorizer.joblib` — `TfidfVectorizer` (TV1)
* `models/text_svd.joblib` — `TruncatedSVD(64)` (TV1)
* `models/text_stat_scaler.joblib` — scaler cho 8 đặc trưng thống kê tiếng Việt (TV1)
* `models/image_pca.joblib` — `PCA(64)` (TV2)
* `models/final_scaler.joblib` — `StandardScaler` sau khi ghép 137D (TV3)

**4 mô hình chính (vô địch trên Validation, dùng cho Tab 1):**
* `models/best_task1.joblib` — `Ridge(alpha=0.1)` cho Task 1 (TV3 chốt)
* `models/best_task2.joblib` — `MultiOutput LinearSVC(C=0.01, balanced)` cho Task 2 mở rộng (TV3 chốt)
* `models/best_task3.joblib` — `LinearSVC(C=0.1)` cho Task 3 (TV3 chốt)
* `models/best_task4.joblib` — `Pipeline(PCA(3) + KMeans++ k=3)` cho Task 4 (**TV2 sở hữu & xuất ở `#8`**)

**5 mô hình bổ sung (hiển thị suy luận đầy đủ cả 6 thuật toán trên Tab 2):**
* `models/cand_tv1_task1_rf.joblib` — `RandomForestRegressor` đối chứng Task 1 (TV1)
* `models/cand_tv1_task2_rf.joblib` — `RandomForest` `ClassifierChain` đối chứng Task 2 (TV1)
* `models/cand_tv1_task3_dt.joblib` — `DecisionTreeClassifier(gini, max_depth=6)` (TV1)
* `models/cand_tv1_task3_rf.joblib` — `RandomForestClassifier` đối chứng Task 3 (TV1)
* `models/dbscan_detector.joblib` — `dict` đóng gói bộ phát hiện ngoại lai DBSCAN trên `PCA(3)` (`pca`, `nn` `NearestNeighbors(n_neighbors=1)` trên `861` điểm lõi, `core_labels`, `eps=1.0`, `min_samples=8`, `n_core_points=861`), xuất từ `03_4_dbscan.ipynb` (TV2)
