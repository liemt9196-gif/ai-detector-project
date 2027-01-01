# Hướng dẫn cài đặt môi trường & chuẩn bị trước khi code (`SETUP.md`)

> **BƯỚC 0 — BẮT BUỘC LÀM ĐẦU TIÊN:** Mọi thành viên (**TV1, TV2, TV3**) phải hoàn thành xong toàn bộ file này **trước khi bắt đầu bất kỳ Issue nào (`#1–#13`)**. Nhờ vậy các Issue sau không cần lặp lại bước cài môi trường và không bị xung đột phiên bản thư viện.

---

## 1. Yêu cầu chung trên cả 3 máy

* **Python:** `>= 3.12` (khuyến nghị đúng **`3.12.10`** — bắt buộc vì `numpy==2.5.4` yêu cầu `Python >= 3.12`; kiểm tra bằng `python --version`).
* **Git** đã cài sẵn trên máy (kiểm tra bằng `git --version`).
* **Editor khuyên dùng:** VS Code (cài extension **Python** và **Jupyter**) hoặc JupyterLab / Google Colab (tùy chọn cho TV2 chạy MobileNetV2 nhanh hơn).
* **Tài khoản GitHub** đã accept lời mời **Collaborator** vào repo:
  `https://github.com/liemt9196-gif/ai-detector-project`
* **Quyền truy cập thư mục Google Drive chung:** `https://drive.google.com/drive/folders/1qNA33U7AuMYII9PQAquMQahJz6Tn57xZ` *(TV1 share quyền Editor cho TV2, TV3)*.

---

## 2. Clone repo về máy

```powershell
git clone https://github.com/liemt9196-gif/ai-detector-project.git
cd ai-detector-project
```

*(Tạo thêm môi trường ảo `.venv` để tránh xung đột thư viện giữa các môn học — không bắt buộc nhưng khuyên dùng:)*

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(Trên macOS / Linux: `source .venv/bin/activate`.)*

---

## 3. Cài đặt thư viện (theo từng thành viên)

> **Phiên bản chuẩn đã đồng bộ giữa các máy (dùng để nạp `.joblib` không lỗi):** `Python 3.12.10` · `numpy==2.5.4` · `pandas==2.2.3` · `scikit-learn==1.8.0` · `joblib==1.5.3`. (Đã ghim sẵn trong `requirements.txt`.)

### A. Cài nhanh đầy đủ (TV1 — cần cho Demo `app.py`)

```powershell
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### B. TV2 (nhánh Image & Clustering)

* **Nếu chạy trên laptop:**

```powershell
pip install numpy==2.5.4 pandas==2.2.3 scikit-learn==1.8.0 joblib==1.5.3 matplotlib pillow jupyter
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

* **Nếu chạy `02b_image_features.ipynb` trên Google Colab (khuyên dùng — GPU miễn phí, chạy MobileNetV2 nhanh hơn nhiều):** trên máy laptop TV2 chỉ cần cài bộ nhẹ (không cần `torch` / `torchvision`). **Lưu ý bắt buộc trên Colab:** trước khi fit & lưu `models/image_pca.joblib`, chạy `!pip install -q scikit-learn==1.8.0 joblib==1.5.3` để khớp phiên bản với TV1/TV3 (tránh Colab mặc định `1.6.x` gây lỗi khi load ở `app.py`), hoặc chỉ dùng Colab xuất `img_emb_*.npy` rồi fit `PCA(64)` trên laptop `sklearn 1.8.0`.

```powershell
pip install numpy==2.5.4 pandas==2.2.3 scikit-learn==1.8.0 joblib==1.5.3 matplotlib pillow jupyter
```

### C. TV3 (Chuẩn bị dữ liệu, Fusion, Ridge, SVM & tổng hợp)

Không cần cài `torch`, `streamlit`, `python-docx`, `pymupdf`:

```powershell
pip install numpy==2.5.4 pandas==2.2.3 scikit-learn==1.8.0 joblib==1.5.3 matplotlib pillow jupyter
```

---

## 4. Kiểm tra sau khi cài (bắt buộc)

Chạy lệnh sau và gửi kết quả **`sklearn`** vào nhóm chat để 3 người đối chiếu phiên bản:

```powershell
python -c "import sys, numpy, pandas, sklearn, joblib; print('Python:', sys.version.split()[0], '| numpy:', numpy.__version__, '| pandas:', pandas.__version__, '| sklearn:', sklearn.__version__, '| joblib:', joblib.__version__)"
```

Kiểm tra `src/config.py` nạp được bình thường:

```powershell
python -c "from src import config; print('RANDOM_STATE:', config.RANDOM_STATE, '| TASK2_LABELS:', config.TASK2_LABELS)"
```

---

## 5. Chuẩn bị thư mục Google Drive chung (dùng cho file nặng)

Do GitHub chặn file lớn (`data/`, `*.npy`, `*.npz`, `models/*.joblib` đã được liệt kê trong `.gitignore`), tạo đúng cấu trúc sau trên **1 thư mục Google Drive chung**:

```text
ai_detector_drive/
├── data/
│   ├── raw/
│   │   ├── text/        # TV1 up vi_human_ai_clean.csv (trieunh/vietnamese.human.ai.news.sets)
│   │   └── images/      # TV2 up 2.000 ảnh (920 ảnh tự nhiên + 80 ảnh sơ đồ/biểu đồ học thuật + 1.000 ảnh AI)
│   ├── cache/           # TV2 up img_emb_train/val/test.npy và img_index_train/val/test.csv
│   └── processed/       # TV3 up reports_*.csv & features_*.npz (+ nhánh Text/Image trung gian)
└── models/              # 14 tệp .joblib (5 preprocessors + 4 best_task + 5 mô hình bổ sung cho Tab 2)
```

**Các đợt bàn giao file nặng (không cần sync liên tục):**
1. **Tối 29/12 (M1):** TV1 up **`vi_human_ai_clean.csv`** + TV2 up **ảnh & `images_manifest.csv`** (`data/raw/`); sau đó TV3 up **`reports_train/val/test.csv`** (`data/processed/`).
2. **Tối 30/12 (M2):** TV1 up nhánh **Text** & `text_*.joblib`, TV2 up **`img_emb_*.npy`**, nhánh **Image** & `image_pca.joblib`; sau đó TV3 up **`features_train/val/test.npz`** & `final_scaler.joblib`.
3. **Tối 31/12 (M3):** TV1 up `cand_tv1_*.joblib`, TV2 up **`best_task4.joblib`** & **`dbscan_detector.joblib`**; sau đó TV3 verify `best_task4.joblib` và up **`best_task1..3.joblib`** (`models/`).
4. **01/01 (M4):** TV1 tải toàn bộ **14 tệp `.joblib`** về máy để hoàn thiện & test `app.py` *(chạy có mạng 1 lần để cache weights `MobileNetV2` ~14 MB trước khi test offline)*.

---

## 6. Quy trình làm việc với GitHub & Issues

1. Vào tab **Issues** trên GitHub, mở đúng Issue được giao (theo Milestone `M1 → M4`).
2. Trước khi bắt đầu làm, luôn cập nhật code mới nhất:

```powershell
git checkout main
git pull --rebase
git checkout -b tvX-ten-viec    # VD: tv2-image-features
```

3. **Nguyên tắc Single Owner (không đè, không trùng việc):** mỗi file code, mỗi file `.joblib`, mỗi thuật toán và mỗi mục báo cáo chỉ có đúng 1 người sở hữu chính (xem bảng phân công ở `README.md` và Mục 6 `docs/project_specification.md`). **Không tự ý sửa `RANDOM_STATE = 42`, `TASK2_LABELS` trong `src/config.py`, `report_id` trong `reports_*.csv`, hoặc file của thành viên khác.**
4. Làm xong → commit, push và mở **Pull Request** ghi **`Closes #<số_issue>`** (VD: `Closes #5`) để **TV1 duyệt & merge**.
5. Khi bắt đầu chặng mới sau khi người khác đã merge, gõ lại `git checkout main && git pull` và tải đúng file mới cần dùng từ Google Drive.

---

## 7. Checklist trước khi bắt đầu Issue đầu tiên

- [ ] Đã accept lời mời Collaborator trên GitHub và `git clone` thành công
- [ ] Đã vào được thư mục Google Drive chung (quyền *Editor*)
- [ ] Đã cài đủ thư viện theo vai trò (Mục 3)
- [ ] Đã gửi kết quả version `Python` + `sklearn` vào nhóm chat (Mục 4)
- [ ] Đã đọc qua [README.md](../README.md) và [project_specification.md](project_specification.md)
- [ ] Đã kiểm tra Issue mình phụ trách ở Milestone `M1` (`#1`, `#2`, `#3`)

---

## 8. Prompt sẵn để copy-paste cho AI (khởi động nhanh cho từng thành viên)

### 8.1. Prompt đọc hiểu toàn bộ Project, xác định giai đoạn hiện tại & việc của mình

Sau khi `git clone` xong, mở AI coding assistant ngay trong thư mục `ai-detector-project`, thay **`[ĐIỀN: TV1 / TV2 / TV3]`** rồi copy-paste nguyên đoạn dưới đây:

```text
Tôi là thành viên [ĐIỀN: TV1 / TV2 / TV3] trong nhóm 3 người làm đồ án cuối kỳ môn Học máy:
"Hệ thống Học máy đa nhiệm (Multi-task) và đa phương thức (Multimodalities: Text tiếng Việt + Image) hỗ trợ giảng viên sàng lọc tỷ lệ nội dung do AI tạo ra trong báo cáo học thuật (tham khảo định vị human-in-the-loop của GPTZero)."

Deadline báo cáo: 04/01/2027 (làm code & Demo trước từ 29/12–01/01, viết báo cáo sau từ 02/01–03/01).
Repo GitHub: https://github.com/liemt9196-gif/ai-detector-project

Hãy thực hiện LẦN LƯỢT 3 bước sau (chưa sửa hay tạo code vội):

BƯỚC 1 — Đọc toàn bộ bối cảnh & quy tắc trong repo:
- `README.md`
- `AGENTS.md`
- `docs/project_specification.md`
- `docs/DATA_CONTRACT.md`
- `docs/SETUP.md`
- `docs/RUN_DEMO.md`
- `src/config.py`
- Liệt kê các file hiện có trong `notebooks/`, `src/`, `results/`, `figures/`, `models/`, `data/`.

BƯỚC 2 — Xác định giai đoạn hiện tại của project:
- Kiểm tra `git status`, `git branch`, `git log -n 10 --oneline` (và nếu máy có `gh` CLI đã đăng nhập thì chạy `gh issue list --state all` và `gh pr list --state all` để xem tiến độ các Issue `#1–#13` và Milestone `M1–M4`).
- Xác định rõ: project đang ở Milestone nào (`M1` / `M2` / `M3` / `M4`), các file bàn giao nào ĐÃ có trên máy/Drive và file nào CHƯA có (đang phải đợi ai).

BƯỚC 3 — Tóm tắt ngắn gọn để tôi bắt tay vào làm ngay:
1. Tóm tắt kiến trúc project (Text tiếng Việt `trieunh/vietnamese.human.ai.news.sets` + Image 2.000 ảnh gồm 80 ảnh học thuật & 6 bộ sinh AI qua MobileNetV2, Early Fusion ~137 chiều, 4 Task, 6 thuật toán chính chia 3 thành viên × 2 thuật toán, luồng 2 giai đoạn: Train/Compare vs. Inference 14 tệp `.joblib` cho đủ 6 thuật toán trên `app.py`).
2. Vai trò, **2 thuật toán chính**, các file được phép sửa và các Issue thuộc về tôi (`[ĐIỀN: TV1 / TV2 / TV3]`).
3. Issue kế tiếp tôi cần làm NGAY lúc này, đầu vào cần có từ bạn khác, đầu ra phải nộp (GitHub vs. Google Drive), và lưu ý kỹ thuật quan trọng nhất.
4. Nếu có Issue nào tôi có thể chuẩn bị trước trong lúc chờ file của thành viên khác, hãy đề xuất cụ thể.

RÀNG BUỘC BẮT BUỘC trong suốt quá trình bạn hỗ trợ tôi:
- Tuyệt đối KHÔNG tự ý sửa `RANDOM_STATE = 42`, thứ tự `TASK2_LABELS` trong `src/config.py`, hoặc khóa chính `report_id`.
- KHÔNG sửa file notebook/code của thành viên khác; làm việc trên nhánh riêng (`tvX-ten-viec`) và mở PR ghi `Closes #<số_issue>` chờ TV1 duyệt.
- Chống Data Leakage: chia Train/Val/Test TRƯỚC KHI trộn dữ liệu; `TfidfVectorizer`, `TruncatedSVD(64)`, `PCA(64)`, `text_stat_scaler`, `final_scaler` CHỈ `.fit()` trên tập `train` (`PCA` chỉ fit trên bài `has_image == 1`); chọn siêu tham số & mô hình vô địch CHỈ trên tập `val` (`test` chỉ chạy báo cáo 1 lần).
- Phép gộp ảnh MobileNetV2 cố định **`[mean, std]` (`2.560` chiều)**; luôn dùng biến cờ `has_image` gốc (KHÔNG đọc từ `X_scaled[:, 136]`).
- Tuân thủ tuyệt đối tên cột, key `.npz`, dtype (`float32`/`int64`), mã hóa `utf-8-sig` và schema 9 cột `results/*.csv` trong `docs/DATA_CONTRACT.md`.
- Task 1 bắt buộc `np.clip(y_pred, 0, 100)` và báo cáo thêm metric `pct_ai_image` riêng trên `has_image == 1`; Task 2 `ClassifierChain` nêu rõ thứ tự `[0, 1, 2, 3]` + đối chứng `order="random"` và nhấn mạnh `Macro-F1`; Task 3 so sánh Decision Tree `entropy` vs. `gini`; Task 4 K-Means++ vs. `init="random"` cố định `random_state=42` và thử thêm `n_init=1`, DBSCAN chọn `eps` bằng `k-distance`.
- KHÔNG commit file nặng (`data/`, `*.npy`, `*.npz`, `models/*.joblib`) lên GitHub.
- Phong cách code (tuân thủ đầy đủ Mục 5 `AGENTS.md`): viết đơn giản, tuần tự thẳng trong cell notebook; không lạm dụng type hints/class/docstring dài hay `try/except` tràn lan; không chèn emoji vào `print()`/comment; không in dòng `"===="` trang trí; comment tiếng Việt ngắn gọn chỉ giải thích *tại sao*; đặt tên biến gần gũi (`X_train`, `X_val`, `y_pred`, `df_reports`, `clf_rf`, `model_ridge`).
```

### 8.2. Prompt phụ nếu gặp lỗi khi cài môi trường trên máy

Copy-paste nếu bước cài thư viện ở Mục 3–4 gặp lỗi:

```text
Tôi là [ĐIỀN: TV1 / TV2 / TV3] đang cài môi trường cho repo `ai-detector-project` theo `docs/SETUP.md` (hệ điều hành: [Windows / macOS / Linux], Python: [phiên bản]).
Tôi vừa chạy lệnh:
[DÁN LỆNH ĐÃ CHẠY]

Và nhận được lỗi sau:
[DÁN TOÀN BỘ LỖI]

Hãy giải thích ngắn gọn nguyên nhân và hướng dẫn lệnh sửa cụ thể để tôi cài đúng gói cần cho vai trò của mình, khớp phiên bản `scikit-learn` với cả nhóm (lưu ý chỉ dùng PyTorch bản CPU nếu cài trên laptop).
```
