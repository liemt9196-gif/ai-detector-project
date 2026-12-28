# AI Content Detection (Text + Image) — Multimodal & Multi-task ML Project

Hệ thống Học máy đa phương thức (**Text tiếng Việt + Image**) hỗ trợ giảng viên sàng lọc ưu tiên các bài nộp cuối kỳ (`.docx`, `.pdf`), ước lượng `% AI`, gắn thẻ nghi vấn đa nhãn, phân mức cảnh báo và gợi ý câu hỏi vấn đáp (*human-in-the-loop*).

Chi tiết thiết kế đầy đủ xem tại [docs/project_specification.md](docs/project_specification.md).
**Mới tham gia repo?** Làm theo [docs/SETUP.md](docs/SETUP.md) và đọc [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) trước khi bắt đầu Issue đầu tiên.

## 6 thuật toán chính (3 thành viên × 2 thuật toán)

| Thành viên | 2 thuật toán chính | File code phụ trách |
| :--- | :--- | :--- |
| **TV1** *(Nhóm trưởng)* | **Decision Tree** (`entropy` vs. `gini`) & **Random Forest** (Cls & Reg) | `02a_text_features.ipynb`, `03a_dt_rf.ipynb`, `app.py` |
| **TV2** | **K-Means++** *(vs. `init='random'`)* & **DBSCAN** | `02b_image_features.ipynb`, `03b_clustering.ipynb` |
| **TV3** | **Ridge Regression** & **SVM** (`LinearSVC` / `SVC`) *(+ Baseline `Dummy*`)* | `01_prepare_data.ipynb`, `02c_fuse_features.ipynb`, `03c_ridge_svm_summary.ipynb` |

## Cấu trúc thư mục

```text
ai_detector_project/
├── data/                # KHÔNG đẩy lên GitHub — chia sẻ qua Google Drive
│   ├── raw/text/        # Dataset ViDetect (tiếng Việt)
│   ├── raw/images/      # Dataset AI vs. Human-Generated Images (224x224)
│   ├── cache/           # Embedding MobileNetV2 từng ảnh gốc (.npy)
│   └── processed/       # reports_*.csv & features_*.npz
├── docs/                # Tài liệu đặc tả dự án
├── figures/             # Biểu đồ xuất cho Chương 4 báo cáo
├── models/              # Preprocessors & 4 mô hình tốt nhất (.joblib, chia sẻ qua Drive)
├── notebooks/           # Mỗi thành viên sở hữu file riêng để tránh conflict
├── results/             # File CSV kết quả metric của từng thành viên
├── src/
│   └── config.py        # Hợp đồng dữ liệu chung (random_state, nhãn, đường dẫn)
├── app.py               # Giao diện Demo Streamlit
└── requirements.txt
```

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

## Các mốc bàn giao (báo cáo 04/01/2027)

* **Tối 29/12:** TV1 & TV2 up data thô lên Drive → TV3 chốt `reports_train/val/test.csv`.
* **Tối 30/12:** TV1 & TV2 up đặc trưng Text & Image → TV3 chốt `features_train/val/test.npz`.
* **Tối 01/01:** TV1 & TV2 xuất `results/*.csv` + model → TV3 chốt 4 file `best_task*.joblib`.
* **Tối 03/01:** Đóng băng code, hoàn thiện báo cáo, slide & thẩm định chéo.
