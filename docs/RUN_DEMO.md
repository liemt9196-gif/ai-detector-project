# Hướng dẫn cài đặt và chạy ứng dụng Web (`app.py`)

Tài liệu này hướng dẫn thành viên trong nhóm (và người đánh giá) chạy đầy đủ ứng dụng web kiểm tra nội dung AI (Tab 1 giao diện người dùng và Tab 2 phân tích 6 thuật toán) trên máy cá nhân.

## Yêu cầu phiên bản

- Python `>= 3.12` (khuyến nghị đúng **`3.12.10`** — bắt buộc vì `numpy==2.5.4` yêu cầu `Python >= 3.12` và để tránh cảnh báo lệch phiên bản `scikit-learn` khi nạp `.joblib`).
- Thư viện đồng bộ cả nhóm: `numpy==2.5.4`, `pandas==2.2.3`, `scikit-learn==1.8.0`, `joblib==1.5.3`, `streamlit==1.69.0`, `pymupdf>=2.3`, `torch` + `torchvision` (bản CPU).
- Không cần GPU. Ứng dụng chạy hoàn toàn trên CPU.

## Bước 1: Lấy mã nguồn mới nhất từ GitHub

Nếu máy chưa clone repo:

```powershell
git clone https://github.com/liemt9196-gif/ai-detector-project.git
cd ai-detector-project
```

Nếu máy đã clone repo từ trước, chuyển về nhánh `main` và cập nhật bản mới nhất:

```powershell
git checkout main
git pull --rebase
```

## Bước 2: Tạo môi trường ảo và cài thư viện

### Trên Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Nếu PowerShell báo lỗi chặn chạy script khi kích hoạt `.venv`, chạy lệnh sau rồi thử lại:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Trên macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Bước 3: Tải các tệp mô hình từ Google Drive chung

Vì tệp `.joblib` và `.npz` nặng nên không lưu trên GitHub mà lưu tại Google Drive chung:

- Thư mục gốc Drive: `https://drive.google.com/drive/folders/1qNA33U7AuMYII9PQAquMQahJz6Tn57xZ`
- Thư mục `models/`: `https://drive.google.com/drive/folders/1AGxz2KHy-VNVIZAUoPcv3kMJPkxfaDz0`

### 3.1. Bắt buộc: 14 tệp trong thư mục `models/`

Tải toàn bộ 14 tệp sau đặt đúng vào thư mục `models/` của repo:

| Nhóm | Tên tệp trong `models/` |
| :--- | :--- |
| Tiền xử lý (5 tệp) | `text_vectorizer.joblib`, `text_svd.joblib`, `text_stat_scaler.joblib`, `image_pca.joblib`, `final_scaler.joblib` |
| Mô hình chính (4 tệp) | `best_task1.joblib`, `best_task2.joblib`, `best_task3.joblib`, `best_task4.joblib` |
| Mô hình phân tích 6 thuật toán (5 tệp) | `cand_tv1_task1_rf.joblib`, `cand_tv1_task2_rf.joblib`, `cand_tv1_task3_rf.joblib`, `cand_tv1_task3_dt.joblib`, `dbscan_detector.joblib` |

### 3.2. Khuyến nghị: tệp dữ liệu nền cho biểu đồ Tab 2

Tải thêm tệp `features_train.npz` từ thư mục `data/processed/` trên Drive và đặt vào `data/processed/features_train.npz` để các biểu đồ SVM, K-Means++ và DBSCAN ở Tab 2 vẽ đúng 1.050 điểm huấn luyện thực tế của nhóm. (Nếu chưa tải tệp này, ứng dụng vẫn chạy bình thường bằng dữ liệu mẫu dự phòng.)

## Bước 4: Kiểm tra nhanh trước khi chạy web

Chạy lệnh sau để xác nhận đủ 14 tệp mô hình và tải sẵn trọng số `MobileNetV2` (~14 MB, chỉ cần có mạng ở lần chạy đầu tiên; những lần sau chạy offline hoàn toàn):

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -c "from src import config; from torchvision import models; missing=[p.name for p in list(config.PREPROCESSOR_PATHS.values())+list(config.BEST_MODEL_PATHS.values())+list(config.EXTRA_MODEL_PATHS.values()) if not p.is_file()]; print('Thieu file:', missing if missing else 'Khong (du 14/14)'); models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT); print('MobileNetV2 san sang!')"

# macOS / Linux
./.venv/bin/python -c "from src import config; from torchvision import models; missing=[p.name for p in list(config.PREPROCESSOR_PATHS.values())+list(config.BEST_MODEL_PATHS.values())+list(config.EXTRA_MODEL_PATHS.values()) if not p.is_file()]; print('Thieu file:', missing if missing else 'Khong (du 14/14)'); models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT); print('MobileNetV2 san sang!')"
```

Kết quả mong đợi:

```text
Thieu file: Khong (du 14/14)
MobileNetV2 san sang!
```

## Bước 5: Khởi chạy ứng dụng web

### Windows (PowerShell)

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### macOS / Linux

```bash
./.venv/bin/streamlit run app.py
```

Trình duyệt sẽ tự mở tại `http://localhost:8501`. Nếu cổng `8501` đang bận, đổi sang cổng khác:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\streamlit.exe run app.py --server.port 8502

# macOS / Linux
./.venv/bin/streamlit run app.py --server.port 8502
```

## Cách sử dụng nhanh khi chạy demo

1. **Tab `Kiểm tra nội dung`:**
   - Dán trực tiếp văn bản tiếng Việt, hoặc tải tệp `.docx`, `.pdf`, `.txt`, hoặc tải một hay nhiều ảnh `.png`, `.jpg`, `.jpeg`, `.webp` rồi bấm `Phân tích`.
   - Có thể bật/tắt công tắc `Highlight câu nghi vấn`, lọc bảng chi tiết từng câu (`Tất cả`, `Nghi vấn AI`, `Trộn lẫn`, `Người viết`), hoặc bấm `Văn bản nhập trực tiếp` / `Tải file mới` ở góc trên phải để xóa kết quả cũ và kiểm tra bài khác.
2. **Tab `Phân tích 6 thuật toán`:**
   - Bấm nút `Xem chi tiết 6 thuật toán →` ở cuối cột phải Tab 1 (hoặc bấm tab `Phân tích 6 thuật toán` ở góc trên trái thanh điều hướng). Mẫu vừa kiểm tra tự đồng bộ sang Tab 2 không cần nhập lại.
   - Thanh Sidebar bật/tắt ở bên trái (chỉ xuất hiện ở Tab 2) gồm 2 nhóm với 7 mục: `CHẾ ĐỘ PHÂN TÍCH` (`Quy trình tổng hợp` 5 bước trên dữ liệu mới) và `CHI TIẾT THUẬT TOÁN` (`Decision Tree`, `Random Forest`, `Ridge Regression`, `SVM`, `K-Means++`, `DBSCAN`), mỗi thuật toán gồm 4 phần và biểu đồ vẽ trực tiếp trên RAM.

## Xử lý lỗi thường gặp

- **Lỗi `Thiếu tệp mô hình trong models/...` hoặc `Thiếu tệp mô hình bổ sung trong models/...`:** Kiểm tra lại Bước 3.1 xem đã tải đủ 14 tệp `.joblib` vào đúng thư mục `models/` chưa (không để lồng trong thư mục con `models/models/`).
- **Cảnh báo `InconsistentVersionWarning` của `scikit-learn`:** Máy đang dùng phiên bản `scikit-learn` khác `1.8.0`. Cài lại đúng phiên bản bằng `pip install scikit-learn==1.8.0 joblib==1.5.3`.
- **Lỗi `ModuleNotFoundError: No module named 'torch'`:** Chạy lại lệnh cài PyTorch CPU ở Bước 2 (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`).
- **Tải file PDF dạng ảnh scan (không có lớp chữ):** Nếu file PDF scan có nhúng ảnh trang kích thước từ `64×64 px` trở lên, ứng dụng sẽ tự động tách ảnh và chạy ở chế độ kiểm tra hình ảnh (`image_only`). Nếu file không có cả văn bản lẫn ảnh hợp lệ, ứng dụng sẽ cảnh báo yêu cầu dán văn bản hoặc tải tệp hợp lệ; nếu file hỏng hoặc đặt mật khẩu bảo vệ, ứng dụng sẽ báo lỗi đọc tệp rõ ràng.
