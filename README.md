# AI Content Detection (Text + Image) — Multimodal & Multi-task ML Project

Hệ thống Học máy đa phương thức (**Text tiếng Việt + Image**) hỗ trợ giảng viên sàng lọc ưu tiên các bài nộp cuối kỳ (`.docx`, `.pdf`), ước lượng `% AI`, gắn thẻ nghi vấn đa nhãn, phân mức cảnh báo và gợi ý câu hỏi vấn đáp (*human-in-the-loop*).

> **BẮT ĐẦU TỪ ĐÂY (Bước 0 — bắt buộc cho cả 3 thành viên):**
> Trước khi nhận hoặc làm bất kỳ Issue nào, hãy hoàn thành toàn bộ **[docs/SETUP.md](docs/SETUP.md)** (clone repo, cài môi trường đúng vai trò, gửi phiên bản `Python`/`sklearn`, vào Google Drive chung, và chạy prompt AI khởi động ở Mục 8) — sau đó mới làm tiếp từ Milestone `M1` → `M4` theo đúng bảng phân công **không trùng lặp** dưới đây.

Chi tiết thiết kế đầy đủ xem tại [docs/project_specification.md](docs/project_specification.md) | Hợp đồng dữ liệu xem tại [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md).

## 6 thuật toán chính (3 thành viên × 2 thuật toán)

| Thành viên | 2 thuật toán chính | File code phụ trách |
| :--- | :--- | :--- |
| **TV1** *(Nhóm trưởng)* | **Decision Tree** (`entropy` vs. `gini`) & **Random Forest** (Cls & Reg) | `02a_text_features.ipynb`, `03a_dt_rf.ipynb`, `app.py` |
| **TV2** | **K-Means++** *(vs. `init='random'`)* & **DBSCAN** | `02b_image_features.ipynb`, `03b_clustering.ipynb` |
| **TV3** | **Ridge Regression** & **SVM** (`LinearSVC` / `SVC`) *(+ Baseline `Dummy*`)* | `01_prepare_data.ipynb`, `02c_fuse_features.ipynb`, `03c_ridge_svm_summary.ipynb` |

## Vai trò các file tài liệu (`.md`)

| File | Nhiệm vụ chính | Khi nào cần đọc |
| :--- | :--- | :--- |
| `README.md` | Trang tổng quan dự án, sơ đồ tuần tự, cấu trúc repo, cách chạy nhanh, quy tắc nhóm & mốc bàn giao. | Đọc đầu tiên khi mở repo. |
| `AGENTS.md` | **Luật trung tâm (Single Source of Truth):** toàn bộ ràng buộc kỹ thuật, chống Data Leakage, Single Owner & quy tắc Git cho cả người và AI coding assistant. | AI tự đọc; thành viên đọc khi cần tra luật nhanh. |
| `docs/SETUP.md` | Hướng dẫn cài môi trường theo từng thành viên (`TV1`/`TV2`/`TV3`), lập Drive chung, quy trình Git/PR và **prompt copy-paste cho AI** (Mục 8). | Đọc trước khi bắt đầu Issue đầu tiên. |
| `docs/DATA_CONTRACT.md` | Hợp đồng cứng: tên cột `reports_*.csv`, key/shape/dtype file `.npz`, schema 9 cột `results/*.csv` và tên 9 file `.joblib`. | Tra cứu mỗi khi xuất hoặc đọc file bàn giao. |
| `docs/project_specification.md` | Bản đặc tả đầy đủ đề tài: 4 Task, 6 thuật toán chính, ràng buộc kỹ thuật, phân công 3 người & cấu trúc báo cáo cuối kỳ. | Đọc để hiểu sâu yêu cầu & khi viết báo cáo. |
| `.github/pull_request_template.md` | Mẫu checklist tự động hiện ra khi thành viên mở Pull Request để TV1 duyệt nhanh. | Tự hiện khi tạo PR trên GitHub. |

## Cấu trúc & nhiệm vụ các thư mục

| Thư mục / File | Nhiệm vụ | Lưu ở đâu |
| :--- | :--- | :--- |
| `data/raw/text/` | Chứa dataset văn bản tiếng Việt **ViDetect** (`videtect_clean.csv`) do TV1 chuẩn bị (`#1`). | Google Drive |
| `data/raw/images/` | Chứa **1.500–2.000 ảnh** AI vs. Human (`human/`, `ai/`, `images_manifest.csv`) do TV2 chuẩn bị (`#2`). | Google Drive |
| `data/cache/` | Cache embedding **MobileNetV2** từng ảnh gốc (`img_emb_*.npy`, `img_index_*.csv`) do TV2 tạo (`#5`) để không phải chạy lại. | Google Drive |
| `data/processed/` | Dữ liệu sau chia & trộn (`reports_*.csv`), đặc trưng từng nhánh (`text_features_*.npz`, `image_features_*.npz`) và vector hợp nhất (`features_*.npz`). | Google Drive |
| `models/` | Lưu 5 file preprocessor, model ứng viên (`cand_tv1_*.joblib`) và 4 mô hình tốt nhất (`best_task1..4.joblib`) để `app.py` nạp chạy tức thì. | Google Drive |
| `docs/` | Tập trung toàn bộ tài liệu `.md` (đặc tả, cài đặt, hợp đồng dữ liệu). | GitHub |
| `notebooks/` | 7 notebook tách riêng theo chủ sở hữu (`01`, `02a/b/c`, `03a/b/c`) để làm song song, tránh merge conflict. | GitHub |
| `src/` | Mã Python dùng chung: `config.py` (hằng số `RANDOM_STATE`, `TASK2_LABELS`, đường dẫn) và `text_utils.py` (TV1 thêm ở `#4` để `app.py` dùng chung logic tiếng Việt). | GitHub |
| `results/` | File CSV kết quả metric chuẩn 9 cột (`dt_rf_metrics.csv`, `clustering_metrics.csv`, `ridge_svm_metrics.csv`, `summary_all_metrics.csv`). | GitHub |
| `figures/` | Biểu đồ `.png` xuất từ notebook (phân bố nhãn, cây quyết định, Confusion Matrix, Elbow/Silhouette, `k-distance`, Ablation) để dán vào Chương 4 báo cáo. | GitHub |
| `.github/` | Cấu hình tự động trên GitHub (chứa mẫu Pull Request template). | GitHub |
| `app.py` | Giao diện Demo **Streamlit** (TV1 hoàn thiện ở `#10`): upload `.docx`/`.pdf`, tách chữ/ảnh, chạy 4 model, highlight câu nghi vấn kiểu GPTZero & gợi ý vấn đáp. | GitHub |
| `requirements.txt` | Danh sách thư viện Python cần cài (PyTorch CPU cài riêng theo lệnh bên dưới). | GitHub |
| `.gitignore` | Chặn file nặng (`data/`, `*.npy`, `*.npz`, `models/*.joblib`) không bị đẩy nhầm lên GitHub. | GitHub |

## Cài đặt môi trường

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Chạy Demo

```bash
streamlit run app.py
```

## Hợp đồng dữ liệu & Quy tắc Git cho nhóm

1. **Không sửa trực tiếp** `RANDOM_STATE = 42` và thứ tự `TASK2_LABELS` trong `src/config.py` khi chưa thống nhất cả nhóm.
2. Sau khi `01_prepare_data.ipynb` xuất `reports_train/val/test.csv`, **không tự ý đổi `report_id`**.
3. Dữ liệu nặng (`data/`, `*.npy`, `*.npz`, `models/*.joblib`) chia sẻ qua **Google Drive chung** theo đúng cấu trúc thư mục ở trên.
4. Mỗi thành viên chỉ sửa notebook của mình (hoặc làm trên nhánh `tv1`, `tv2`, `tv3`) và luôn chạy `git pull --rebase` trước khi `git push`.

## Sơ đồ tuần tự phối hợp cả nhóm (Bước 0 → 04/01/2027)

```mermaid
sequenceDiagram
    autonumber
    participant TV1 as TV1 (Nhóm trưởng)
    participant TV2 as TV2 (Image & Clustering)
    participant TV3 as TV3 (Data, Fusion & Eval)
    participant GH as GitHub Repo
    participant GD as Google Drive chung

    Note over TV1,GD: BƯỚC 0 — CÀI ĐẶT & ĐỌC HIỂU (bắt buộc trước khi làm Issue)
    par Cả 3 thành viên làm song song
        TV1->>GH: Clone repo, đọc README.md -> docs/SETUP.md -> AGENTS.md
        TV1->>TV1: Cài môi trường, chạy Prompt 8.1 đọc DATA_CONTRACT.md & project_specification.md
    and
        TV2->>GH: Clone repo, đọc README.md -> docs/SETUP.md -> AGENTS.md
        TV2->>TV2: Cài môi trường (hoặc Colab), chạy Prompt 8.1 hiểu bối cảnh & vai trò TV2
    and
        TV3->>GH: Clone repo, đọc README.md -> docs/SETUP.md -> AGENTS.md
        TV3->>TV3: Cài gói nhẹ, chạy Prompt 8.1 hiểu bối cảnh & vai trò TV3
    end
    TV1-->>TV3: Gửi version Python/sklearn đối chiếu khớp 3 máy
    TV2-->>TV3: Gửi version Python/sklearn đối chiếu khớp 3 máy

    Note over TV1,GD: M1 — CHỐT DỮ LIỆU (29/12)
    par #1 và #2 chạy song song
        TV1->>GD: #1 Tạo ai_detector_drive (share Editor), up videtect_clean.csv (data/raw/text/)
        TV1->>GH: #1 Dán link Drive vào README.md & SETUP.md
    and
        TV2->>GD: #2 Up 1.500-2.000 ảnh + images_manifest.csv (data/raw/images/)
    end
    TV3->>GD: #3 Tải data thô từ TV1 & TV2
    TV3->>TV3: #3 Chạy 01_prepare_data.ipynb (chia Train/Val/Test TRƯỚC khi trộn)
    TV3->>GD: #3 Up reports_train/val/test.csv (data/processed/)
    TV3->>GH: #3 Mở PR (01_prepare_data.ipynb, figures/label_distribution.png, Closes #3)
    TV1->>GH: Duyệt & Merge PR #3

    Note over TV1,GD: M2 — TRÍCH XUẤT ĐẶC TRƯNG & FUSION (30/12)
    TV1->>GH: git pull (lấy bản mới nhất + tra DATA_CONTRACT.md)
    TV2->>GH: git pull (lấy bản mới nhất + tra DATA_CONTRACT.md)
    par #4 và #5 chạy song song
        TV1->>GD: #4 Tải reports_*.csv -> chạy 02a_text_features.ipynb (SVD fit Train) -> up text_features_*.npz & text_*.joblib
        TV1->>GH: #4 PR src/text_utils.py & 02a_text_features.ipynb (Closes #4)
    and
        TV2->>GD: #5 Tải reports_*.csv -> chạy MobileNetV2 (02b_image_features.ipynb) -> up img_emb_*.npy, image_features_*.npz & image_pca.joblib
        TV2->>GH: #5 PR 02b_image_features.ipynb (Closes #5)
    end
    TV1->>GH: Duyệt & Merge PR #5
    TV3->>GH: git pull & đọc DATA_CONTRACT.md (Mục 4)
    TV3->>GD: #6 Tải text_features_*.npz & image_features_*.npz
    TV3->>TV3: #6 Chạy 02c_fuse_features.ipynb (khớp report_id + StandardScaler fit Train)
    TV3->>GD: #6 Up features_train/val/test.npz & final_scaler.joblib
    TV3->>GH: #6 PR 02c_fuse_features.ipynb (Closes #6)
    TV1->>GH: Duyệt & Merge PR #6

    Note over TV1,GD: M3 — TRAIN 6 THUẬT TOÁN & ĐÁNH GIÁ (31/12)
    par #7, #8 và phần train của #9 chạy song song
        TV1->>GD: #7 Tải features_*.npz -> chạy 03a_dt_rf.ipynb (DT entropy/gini & RF) -> up cand_tv1_*.joblib
        TV1->>GH: #7 PR results/dt_rf_metrics.csv & figures/dt_*, rf_* (Closes #7)
    and
        TV2->>GD: #8 Tải features_*.npz -> chạy 03b_clustering.ipynb (K-Means++ vs random, DBSCAN) -> up best_task4.joblib
        TV2->>GH: #8 PR results/clustering_metrics.csv & figures/kmeans_*, dbscan_* (Closes #8)
    and
        TV3->>GD: #9 Tải features_*.npz -> train Ridge (np.clip), SVM, Baseline, Ablation
    end
    TV1->>GH: Duyệt & Merge PR #8
    TV3->>GH: git pull lấy dt_rf_metrics.csv & clustering_metrics.csv
    TV3->>GD: #9 Tải cand_tv1_*.joblib & verify best_task4.joblib -> chốt & up best_task1..3.joblib
    TV3->>GH: #9 PR summary_all_metrics.csv, figures/ablation_*, comparison_* (Closes #9)
    TV1->>GH: Duyệt & Merge PR #9

    Note over TV1,GD: M4 — DEMO STREAMLIT (01/01)
    TV1->>GH: git pull (lấy src/text_utils.py, config.py mới nhất)
    TV1->>GD: #10 Tải đủ 5 preprocessors + 4 best_task1..4.joblib về models/
    TV1->>TV1: #10 Code app.py (highlight câu kiểu GPTZero, N/A khi 0 ảnh, câu hỏi vấn đáp) & test 3 file .docx/.pdf
    TV1->>GH: #10 PR app.py (Closes #10)

    Note over TV1,GD: VIẾT BÁO CÁO & ĐÓNG BĂNG (02/01 - 03/01)
    par Viết báo cáo song song trên Google Docs chung
        TV1->>TV1: Viết Ch.1, 2.2-2.3 (DT/RF), 3.1, 4.1, Ch.5
    and
        TV2->>TV2: #11 Viết 2.1-2.2 (ảnh/Cluster), 3.2 flowchart, 3.3 Chạy tay, 4.3b & 4.4b
    and
        TV3->>TV3: #12 Viết 2.2-2.3 (Ridge/SVM), 3.4 Pseudocode, 4.2, 4.3a, 4.4a, 4.5, 4.6
    end
    TV1->>GH: #13 Đóng băng code, kiểm tra app.py offline, quay video dự phòng, ghép PDF & chuyển Public nếu cần
    Note over TV1,TV3: #13 Cả nhóm thẩm định chéo (Task 2 Multi-label, Mục 3.3, luồng 4 model) -> BÁO CÁO 04/01
```

## Các mốc bàn giao (báo cáo 04/01/2027)

* **Tối 29/12:** TV1 & TV2 up data thô lên Drive → TV3 chốt `reports_train/val/test.csv`.
* **Tối 30/12:** TV1 & TV2 up đặc trưng Text & Image → TV3 chốt `features_train/val/test.npz`.
* **Tối 01/01:** TV1 & TV2 xuất `results/*.csv` + model → TV3 chốt 4 file `best_task*.joblib`.
* **Tối 03/01:** Đóng băng code, hoàn thiện báo cáo, slide & thẩm định chéo.
