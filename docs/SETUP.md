# Hướng dẫn cài đặt môi trường & chuẩn bị trước khi code (`SETUP.md`)

Tài liệu này dành cho cả **3 thành viên (TV1, TV2, TV3)** thực hiện **trước khi bắt tay vào Issue đầu tiên**.

---

## 1. Yêu cầu chung trên cả 3 máy

* **Python:** `3.10`, `3.11`, hoặc `3.12` (kiểm tra bằng `python --version`).
* **Git** đã cài sẵn trên máy (kiểm tra bằng `git --version`).
* **Editor khuyên dùng:** VS Code (cài extension **Python** và **Jupyter**) hoặc JupyterLab / Google Colab (tùy chọn cho TV2 chạy MobileNetV2 nhanh hơn).
* **Tài khoản GitHub** đã accept lời mời **Collaborator** vào repo:
  `https://github.com/liemt9196-gif/ai-detector-project`
* **Quyền truy cập thư mục Google Drive chung** (TV1 tạo và share quyền *Editor* cho TV2, TV3).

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

> **Lưu ý:** Cả nhóm cố gắng cài **cùng phiên bản `scikit-learn`** để file `.joblib` train ở máy TV1/TV3 nạp vào `app.py` ở máy TV1 không bị lỗi lệch phiên bản.

### A. Cài nhanh đầy đủ (TV1 — cần cho Demo `app.py`)

```powershell
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### B. TV2 (nhánh Image & Clustering)

* **Nếu chạy trên laptop:**

```powershell
pip install numpy pandas scikit-learn matplotlib seaborn scipy joblib pillow opencv-python jupyter
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

* **Nếu chạy `02b_image_features.ipynb` trên Google Colab (khuyên dùng — GPU miễn phí, chạy MobileNetV2 nhanh hơn nhiều):** trên máy laptop TV2 chỉ cần cài bộ nhẹ (không cần `torch` / `torchvision`):

```powershell
pip install numpy pandas scikit-learn matplotlib seaborn scipy joblib pillow jupyter
```

### C. TV3 (Chuẩn bị dữ liệu, Fusion, Ridge, SVM & tổng hợp)

Không cần cài `torch`, `streamlit`, `python-docx`, `pymupdf`:

```powershell
pip install numpy pandas scikit-learn matplotlib seaborn scipy joblib pillow jupyter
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
│   │   ├── text/        # TV1 up dataset ViDetect
│   │   └── images/      # TV2 up 1.500–2.000 ảnh AI vs. Human (+ ảnh sơ đồ/biểu đồ thật)
│   ├── cache/           # TV2 up img_emb_train/val/test.npy
│   └── processed/       # TV3 up reports_*.csv & features_*.npz (+ nhánh Text/Image trung gian)
└── models/              # Preprocessors + 4 file best_task*.joblib
```

**Chỉ 4 lần bàn giao file nặng (không cần sync liên tục):**
1. **29/12:** TV1 up **ViDetect** + TV2 up **ảnh** (`data/raw/`).
2. **29/12:** TV3 up **`reports_train/val/test.csv`** (`data/processed/`).
3. **30/12:** TV1 up nhánh **Text**, TV2 up **`img_emb_*.npy` & nhánh Image**, TV3 up **`features_train/val/test.npz`**.
4. **01/01:** TV3 up **preprocessors + 4 file `best_task*.joblib`** (`models/`) cho TV1 chạy `app.py`.

---

## 6. Quy trình làm việc với GitHub & Issues

1. Vào tab **Issues** trên GitHub, mở đúng Issue được giao (theo Milestone `M1 → M4`).
2. Trước khi bắt đầu làm, luôn cập nhật code mới nhất:

```powershell
git checkout main
git pull --rebase
git checkout -b tvX-ten-viec    # VD: tv2-image-features
```

3. Chỉ chỉnh sửa file thuộc quyền sở hữu của mình (đã ghi rõ trong `README.md` và trong từng Issue). **Không tự ý đổi `RANDOM_STATE = 42`, `TASK2_LABELS` trong `src/config.py` hoặc `report_id` trong `reports_*.csv`.**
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
