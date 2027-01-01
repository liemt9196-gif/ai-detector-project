# AI Content Detection (Text + Image) — Multi-task & Multimodalities ML Project

Hệ thống Học máy **Đa nhiệm (Multi-task)** và **Đa phương thức (Multimodalities: Text tiếng Việt + Image)** hỗ trợ giảng viên sàng lọc ưu tiên các bài nộp cuối kỳ (`.docx`, `.pdf`), ước lượng `% AI`, gắn thẻ nghi vấn mở rộng (4 nhãn), phân mức cảnh báo và trực quan hóa 6 thuật toán (*human-in-the-loop*).

* **Google Drive chung:** `https://drive.google.com/drive/folders/1qNA33U7AuMYII9PQAquMQahJz6Tn57xZ` *(chứa `data/` và `models/` — TV1 share quyền Editor cho TV2, TV3)*
* **BẮT ĐẦU TỪ ĐÂY (Bước 0 — bắt buộc cho cả 3 thành viên):**
> Trước khi nhận hoặc làm bất kỳ Issue nào, hãy hoàn thành toàn bộ **[docs/SETUP.md](docs/SETUP.md)** (clone repo, cài môi trường đúng vai trò, gửi phiên bản `Python`/`sklearn`, vào Google Drive chung, và chạy prompt AI khởi động ở Mục 8) — sau đó mới làm tiếp từ Milestone `M1` → `M4` theo đúng bảng phân công **không trùng lặp** dưới đây.

Chi tiết thiết kế đầy đủ xem tại [docs/project_specification.md](docs/project_specification.md) | Hợp đồng dữ liệu xem tại [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md).

## 6 thuật toán chính (3 thành viên × 2 thuật toán)

| Thành viên | 2 thuật toán chính | File code phụ trách |
| :--- | :--- | :--- |
| **TV1** *(Nhóm trưởng)* | **Decision Tree** (`entropy` vs. `gini`) & **Random Forest** (Cls & Reg) | `src/text_utils.py`, `02a_text_features.ipynb`, `03_1_decision_tree.ipynb`, `03_2_random_forest.ipynb`, `app.py` |
| **TV2** | **K-Means++** *(vs. `init='random'`)* & **DBSCAN** | `02b_image_features.ipynb`, `03_3_kmeans_plus_plus.ipynb`, `03_4_dbscan.ipynb` |
| **TV3** | **Ridge Regression** & **SVM** (`LinearSVC` / `SVC`) *(+ Baseline `Dummy*`)* | `01_prepare_data.ipynb`, `02c_fuse_features.ipynb`, `03_5_ridge_regression.ipynb`, `03_6_svm.ipynb`, `04_evaluation_summary.ipynb` |

## Vai trò các file tài liệu (`.md`)

| File | Nhiệm vụ chính | Khi nào cần đọc |
| :--- | :--- | :--- |
| `README.md` | Trang tổng quan dự án, sơ đồ tuần tự, cấu trúc repo, cách chạy nhanh, quy tắc nhóm & mốc bàn giao. | Đọc đầu tiên khi mở repo. |
| `AGENTS.md` | **Luật trung tâm (Single Source of Truth):** toàn bộ ràng buộc kỹ thuật, chống Data Leakage, Single Owner & quy tắc Git cho cả người và AI coding assistant. | AI tự đọc; thành viên đọc khi cần tra luật nhanh. |
| `docs/SETUP.md` | Hướng dẫn cài môi trường theo từng thành viên (`TV1`/`TV2`/`TV3`), lập Drive chung, quy trình Git/PR và **prompt copy-paste cho AI** (Mục 8). | Đọc trước khi bắt đầu Issue đầu tiên. |
| `docs/RUN_DEMO.md` | Hướng dẫn chi tiết 5 bước tải 14 tệp mô hình, kiểm tra môi trường và chạy ứng dụng web `app.py` (Tab 1 và Tab 2). | Đọc khi cần chạy web demo trên máy bất kỳ. |
| `docs/DATA_CONTRACT.md` | Hợp đồng cứng: tên cột `reports_*.csv`, key/shape/dtype file `.npz`, schema 9 cột `results/*.csv` và danh sách 14 tệp `.joblib`. | Tra cứu mỗi khi xuất hoặc đọc file bàn giao. |
| `docs/project_specification.md` | Bản đặc tả đầy đủ đề tài: 4 Task, 6 thuật toán chính, ràng buộc kỹ thuật, phân công 3 người & cấu trúc báo cáo cuối kỳ. | Đọc để hiểu sâu yêu cầu & khi viết báo cáo. |
| `.github/pull_request_template.md` | Mẫu checklist tự động hiện ra khi thành viên mở Pull Request để TV1 duyệt nhanh. | Tự hiện khi tạo PR trên GitHub. |

## Cấu trúc & nhiệm vụ các thư mục

| Thư mục / File | Nhiệm vụ | Lưu ở đâu |
| :--- | :--- | :--- |
| `data/raw/text/` | Chứa dataset văn bản tiếng Việt Người vs. AI (`vi_human_ai_clean.csv` — `trieunh/vietnamese.human.ai.news.sets`, Apache 2.0) do TV1 chuẩn bị (`#1`). | Google Drive |
| `data/raw/images/` | Chứa **2.000 ảnh** cân bằng (`920` ảnh tự nhiên + `80` ảnh sơ đồ/biểu đồ học thuật + `1.000` ảnh AI từ 6 bộ sinh; `human/`, `ai/`, `images_manifest.csv`) do TV2 chuẩn bị (`#2`). | Google Drive |
| `data/cache/` | Cache embedding **MobileNetV2** từng ảnh gốc (`img_emb_*.npy`, `img_index_*.csv`) do TV2 tạo (`#5`) để không phải chạy lại. | Google Drive |
| `data/processed/` | Dữ liệu sau chia & trộn (`reports_*.csv`), đặc trưng từng nhánh (`text_features_*.npz`, `image_features_*.npz`) và vector hợp nhất (`features_*.npz`). | Google Drive |
| `models/` | Lưu **14 tệp `.joblib`**: 5 file preprocessor, 4 mô hình ứng viên RF/DT (`cand_tv1_*.joblib`), `best_task4.joblib` và `dbscan_detector.joblib` (TV2), `best_task1..3.joblib` (TV3) để `app.py` nạp chạy đủ 6 thuật toán. | Google Drive |
| `docs/` | Tập trung tài liệu `.md` (đặc tả, cài đặt, hợp đồng dữ liệu, hướng dẫn demo), sơ đồ `sequence_diagram.jpg` và báo cáo cuối kỳ (`BAO_CAO_CUOI_KY_AI_SCREEN.docx`, `.pdf`). | GitHub |
| `notebooks/` | 11 notebook tách riêng (`01`, `02a/b/c`, **`03_1..03_6` mỗi file đúng 1 thuật toán**, và `04_evaluation_summary.ipynb`) để dễ tìm khi bảo vệ & tránh merge conflict. | GitHub |
| `src/` | Mã Python dùng chung: `config.py` (hằng số `RANDOM_STATE`, `TASK2_LABELS`, đường dẫn) và `text_utils.py` (TV1 thêm ở `#4` để `app.py` dùng chung logic tiếng Việt). | GitHub |
| `results/` | File CSV kết quả metric chuẩn 9 cột (`decision_tree_metrics.csv`, `random_forest_metrics.csv`, `kmeans_metrics.csv`, `dbscan_metrics.csv`, `ridge_metrics.csv`, `svm_metrics.csv`, `summary_all_metrics.csv`). | GitHub |
| `figures/` | 19 biểu đồ/ảnh minh họa `.png` và 2 tệp nguồn sơ đồ `.drawio` dùng trong báo cáo Chương 3–4. | GitHub |
| `.github/` & `.streamlit/` | Mẫu Pull Request template (`.github/`) và cấu hình giao diện sáng (`.streamlit/config.toml`). | GitHub |
| `app.py` | Ứng dụng web **Streamlit** 2 tab: Tab 1 kiểm tra văn bản, `.docx`/`.pdf`/`.txt` và hình ảnh kèm highlight từng câu; Tab 2 phân tích quy trình tổng hợp 5 bước và đường đi suy luận của cả 6 thuật toán. | GitHub |
| `requirements.txt` | Danh sách thư viện Python cần cài (PyTorch CPU cài riêng theo lệnh bên dưới). | GitHub |
| `.gitignore` | Chặn file nặng (`data/`, `*.npy`, `*.npz`, `models/*.joblib`) không bị đẩy nhầm lên GitHub. | GitHub |

## Cài đặt môi trường

Xem hướng dẫn đầy đủ theo từng thành viên (`TV1` / `TV2` / `TV3`) và kiểm tra phiên bản `scikit-learn` tại **[docs/SETUP.md](docs/SETUP.md)**. Lệnh cài đầy đủ (máy TV1 / Demo):

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Chạy Demo Web (`app.py`)

Xem hướng dẫn đầy đủ từng bước (lấy code, tải đủ 14 tệp `.joblib` từ Drive, kiểm tra offline `MobileNetV2` và xử lý lỗi) tại **[docs/RUN_DEMO.md](docs/RUN_DEMO.md)**.

Lệnh chạy nhanh khi đã cài môi trường và tải đủ tệp mô hình:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\streamlit.exe run app.py

# macOS / Linux
./.venv/bin/streamlit run app.py
```

## Hợp đồng dữ liệu & Quy tắc Git cho nhóm

1. **Không sửa trực tiếp** `RANDOM_STATE = 42` và thứ tự `TASK2_LABELS` trong `src/config.py` khi chưa thống nhất cả nhóm.
2. Sau khi `01_prepare_data.ipynb` xuất `reports_train/val/test.csv`, **không tự ý đổi `report_id`**.
3. Dữ liệu nặng (`data/`, `*.npy`, `*.npz`, `models/*.joblib`) chia sẻ qua **Google Drive chung** theo đúng cấu trúc thư mục ở trên.
4. Mỗi thành viên chỉ sửa file của mình (làm trên nhánh riêng `tvX-ten-viec`, mở PR ghi `Closes #<số_issue>`) và luôn chạy `git pull --rebase` trước khi `git push`.

## Sơ đồ tuần tự phối hợp cả nhóm (Bước 0 → 04/01/2027)

![Sơ đồ tuần tự phối hợp cả nhóm (Bước 0 → 04/01/2027)](docs/sequence_diagram.jpg)

<details>
<summary>Xem mã nguồn Mermaid (bản chỉnh sửa trên GitHub)</summary>

```mermaid
sequenceDiagram
    autonumber
    participant TV1 as TV1 - Nhóm trưởng
    participant TV2 as TV2 - Image và Clustering
    participant TV3 as TV3 - Data, Fusion và Eval
    participant GH as GitHub Repo
    participant GD as Google Drive chung

    Note over TV1,GD: BƯỚC 0 — CÀI ĐẶT VÀ ĐỌC HIỂU (bắt buộc trước mọi Issue)
    par Cả 3 thành viên làm song song
        TV1->>GH: Clone repo, đọc README → SETUP → AGENTS
        TV1->>TV1: Cài môi trường, chạy Prompt 8.1
    and
        TV2->>GH: Clone repo, đọc README → SETUP → AGENTS
        TV2->>TV2: Cài môi trường hoặc Colab, chạy Prompt 8.1
    and
        TV3->>GH: Clone repo, đọc README → SETUP → AGENTS
        TV3->>TV3: Cài gói nhẹ, chạy Prompt 8.1
    end
    TV1-->>TV3: Gửi version Python/sklearn
    TV2-->>TV3: Gửi version Python/sklearn

    Note over TV1,GD: M1 — CHỐT DỮ LIỆU (29/12)
    par Issue 1 và Issue 2 chạy song song
        TV1->>GD: Issue 1 - Tạo Drive chung, up vi_human_ai_clean.csv
        TV1->>GH: Issue 1 - Dán link Drive vào README và SETUP
    and
        TV2->>GD: Issue 2 - Up 2.000 ảnh và images_manifest.csv
    end
    TV3->>GD: Issue 3 - Tải data thô từ TV1 và TV2
    TV3->>TV3: Issue 3 - Chạy 01_prepare_data.ipynb (chia trước khi trộn)
    TV3->>GD: Issue 3 - Up reports_train/val/test.csv
    TV3->>GH: Issue 3 - PR 01_prepare_data.ipynb và hình phân bố nhãn
    TV1->>GH: Duyệt và Merge PR 3

    Note over TV1,GD: M2 — ĐẶC TRƯNG VÀ FUSION (30/12)
    TV1->>GH: git pull và đọc DATA_CONTRACT.md
    TV2->>GH: git pull và đọc DATA_CONTRACT.md
    par Issue 4 và Issue 5 chạy song song
        TV1->>GD: Issue 4 - Tải reports → chạy 02a → up text_features và text joblib
        TV1->>GH: Issue 4 - PR src/text_utils.py và 02a_text_features.ipynb
    and
        TV2->>GD: Issue 5 - Tải reports → MobileNetV2 02b → up npy, image_features, pca
        TV2->>GH: Issue 5 - PR 02b_image_features.ipynb
    end
    TV1->>GH: Duyệt và Merge PR 5
    TV3->>GH: git pull và đọc DATA_CONTRACT.md (Mục 4)
    TV3->>GD: Issue 6 - Tải text_features và image_features
    TV3->>TV3: Issue 6 - Chạy 02c_fuse_features.ipynb (StandardScaler fit Train)
    TV3->>GD: Issue 6 - Up features_train/val/test.npz và final_scaler.joblib
    TV3->>GH: Issue 6 - PR 02c_fuse_features.ipynb
    TV1->>GH: Duyệt và Merge PR 6

    Note over TV1,GD: M3 — TRAIN 6 THUẬT TOÁN VÀ ĐÁNH GIÁ (31/12)
    par Issue 7, Issue 8 và phần train Issue 9 chạy song song
        TV1->>GD: Issue 7 - Tải features → chạy 03_1 (DT), 03_2 (RF) → up cand_tv1 joblib
        TV1->>GH: Issue 7 - PR decision_tree_metrics, random_forest_metrics và biểu đồ
    and
        TV2->>GD: Issue 8 - Tải features → chạy 03_3 (K-Means++), 03_4 (DBSCAN) → up best_task4.joblib và dbscan_detector.joblib
        TV2->>GH: Issue 8 - PR kmeans_metrics, dbscan_metrics và biểu đồ
    and
        TV3->>GD: Issue 9 - Tải features → chạy 03_5 (Ridge), 03_6 (SVM) và 04 (Baseline, Ablation)
    end
    TV1->>GH: Duyệt và Merge PR 8
    TV3->>GH: git pull lấy các file metrics CSV của TV1 và TV2
    TV3->>GD: Issue 9 - Tải cand_tv1, verify best_task4 → up best_task1..3.joblib
    TV3->>GH: Issue 9 - PR summary_all_metrics.csv và biểu đồ Ablation/so sánh
    TV1->>GH: Duyệt và Merge PR 9

    Note over TV1,GD: M4 — DEMO STREAMLIT (01/01)
    TV1->>GH: git pull lấy code mới nhất
    TV1->>GD: Issue 10 - Tải đủ 14 tệp .joblib (5 preprocessors, 4 best_task1..4, 5 mô hình bổ sung)
    TV1->>TV1: Issue 10 - Code app.py (Tab 1 highlight ML, N/A 0 ảnh; Tab 2 phân tích 6 thuật toán) và test file thật
    TV1->>GH: Issue 10 - PR app.py

    Note over TV1,GD: BÁO CÁO VÀ ĐÓNG BĂNG (02/01–03/01)
    par Viết báo cáo song song
        TV1->>TV1: Ch.1, 2.2–2.3 DT/RF, 3.1, 4.1, 4.6 Demo, Ch.5
    and
        TV2->>TV2: Issue 11 - 2.1–2.2 ảnh/Cluster, 3.2, 3.3 Chạy tay, 4.3, 4.4.2
    and
        TV3->>TV3: Issue 12 - 2.2–2.3 Ridge/SVM, 3.4, 4.2, 4.3, 4.4.1, 4.5, 4.7
    end
    TV1->>GH: Issue 13 - Đóng băng code, test offline, ghép PDF, chuyển Public
    Note over TV1,TV3: Issue 13 - Thẩm định chéo (Multi-task & Multimodalities, 6 thuật toán) → BÁO CÁO 04/01/2027
```

</details>

## Các mốc bàn giao (báo cáo 04/01/2027)

* **Tối 29/12 (M1):** TV1 & TV2 up data thô lên Drive → TV3 chốt `reports_train/val/test.csv`.
* **Tối 30/12 (M2):** TV1 & TV2 up đặc trưng Text & Image → TV3 chốt `features_train/val/test.npz`.
* **Tối 31/12 (M3):** TV1 & TV2 xuất `results/*.csv`, TV1 up `cand_tv1_*.joblib`, TV2 chốt `best_task4.joblib` & `dbscan_detector.joblib` → TV3 chốt `summary_all_metrics.csv` & `best_task1..3.joblib`.
* **Tối 01/01 (M4):** TV1 hoàn thiện & test thật Demo `app.py`.
* **02/01 – 03/01:** Viết báo cáo, đóng băng code, thẩm định chéo & tập bảo vệ (`#13`).
