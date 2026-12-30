import hashlib
import html
import io
import time

import joblib
import numpy as np
import pandas as pd
import pymupdf
import streamlit as st
import torch
import torch.nn as nn
from docx import Document
from PIL import Image
from torchvision import models

from src import config
from src.text_utils import (
    TEXT_STAT_NAMES,
    VI_AI_CONNECTORS,
    extract_text_stats,
    normalize_text,
    score_sentence_suspicion,
    split_sentences_vi,
)

# ==============================================================================
# Cau hinh trang & giao dien hien dai kieu GPTZero (khong sidebar tho, khong mau do mac dinh)
# ==============================================================================
st.set_page_config(
    page_title="AI Detector — Sàng lọc báo cáo học thuật",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
/* An thanh cong cu mac dinh va nut Sidebar/Deploy cua Streamlit */
[data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="collapsedControl"], [data-testid="stSidebar"] { display: none !important; }
[data-testid="stHeader"] { background: rgba(244, 246, 249, 0.85) !important; height: 2.4rem !important; }

[data-testid="stAppViewContainer"] {
    background-color: #F4F6F9;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
}
.block-container {
    padding-top: 2.3rem !important;
    padding-bottom: 2.8rem !important;
    max-width: 1220px !important;
}

/* Thanh dieu huong tren cung sach se giong web app that */
.gz-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.75rem 1.25rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    margin-bottom: 1.25rem;
}
.gz-brand { display: flex; align-items: center; gap: 0.75rem; }
.gz-brand-text { display: flex; flex-direction: column; }
.gz-brand-title {
    font-size: 1.12rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.gz-brand-sub { font-size: 0.79rem; color: #64748B; margin-top: 1px; }
.gz-nav-right { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
.gz-chip {
    font-size: 0.76rem;
    font-weight: 600;
    color: #1E3A8A;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
}
.gz-chip-muted {
    font-size: 0.76rem;
    font-weight: 600;
    color: #475569;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
}

/* The trang phang noi nhe kieu GPTZero (radius 16px, bong mo cuc nhe) */
.gz-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.3rem 1.45rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.03);
    margin-bottom: 1rem;
}

/* Dong bo khung st.container(border=True) voi .gz-panel de 2 cot dep dong nhat */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    padding: 0.45rem 0.55rem !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.03) !important;
}

/* Dong bo nut popover Mo hinh voi thanh nav tren cung */
[data-testid="stPopover"] > button {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    min-height: 60px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
    font-weight: 600 !important;
    color: #0F172A !important;
}

/* Lam dep khung keo tha file upload cua Streamlit cho gon va tinh te */
[data-testid="stFileUploader"] section {
    background-color: #F8FAFC !important;
    border: 1.5px dashed #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 0.95rem 1.15rem !important;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
[data-testid="stFileUploader"] section:hover {
    border-color: #1E3A8A !important;
    background-color: #EFF6FF !important;
}
[data-testid="stFileUploader"] button {
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.or-divider {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    color: #94A3B8;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 0.25rem 0 0.45rem 0;
}
.or-divider::before, .or-divider::after {
    content: "";
    flex: 1;
    height: 1px;
    background: #E2E8F0;
}

/* Lam dep textarea & nut bam */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 0.9rem 1rem !important;
    font-size: 0.95rem !important;
    line-height: 1.68 !important;
    color: #0F172A !important;
}
.stTextArea textarea:focus {
    border-color: #1E3A8A !important;
    box-shadow: 0 0 0 2px rgba(30, 58, 138, 0.12) !important;
}
.stButton > button {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    padding: 0.42rem 0.9rem !important;
}

/* Khung giay doc highlight ben trai */
.doc-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding-bottom: 0.85rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid #F1F5F9;
}
.doc-name { font-size: 1rem; font-weight: 700; color: #0F172A; }
.doc-stats {
    font-size: 0.79rem;
    color: #64748B;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
}
.hl-legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.85rem;
    font-size: 0.8rem;
    color: #475569;
    margin-bottom: 0.95rem;
    padding: 0.5rem 0.75rem;
    background: #F8FAFC;
    border-radius: 8px;
}
.dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 5px;
    vertical-align: middle;
}
.gz-reader {
    font-size: 0.98rem;
    line-height: 1.92;
    color: #1E293B;
    max-height: 540px;
    overflow-y: auto;
    padding-right: 0.4rem;
}
.gz-reader p { margin: 0 0 1rem 0; }
.gz-reader p:last-child { margin-bottom: 0; }
.hl-high {
    background-color: #FED7AA;
    border-bottom: 2px solid #EA580C;
    padding: 1px 3px;
    border-radius: 3px;
}
.hl-mid {
    background-color: #FEF08A;
    border-bottom: 2px solid #D97706;
    padding: 1px 3px;
    border-radius: 3px;
}

/* Bang ket qua ben phai kieu GPTZero */
.verdict-banner {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem 1.05rem;
    border-radius: 12px;
    border: 1px solid;
    margin-bottom: 1.05rem;
}
.vb-low { background: #F0FDFA; border-color: #99F6E4; }
.vb-mid { background: #FFFBEB; border-color: #FDE68A; }
.vb-high { background: #FFF7ED; border-color: #FDBA74; }
.vb-idle { background: #F8FAFC; border-color: #E2E8F0; }

.v-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 0.2rem;
}
.v-title { font-size: 1.08rem; font-weight: 800; line-height: 1.25; margin-bottom: 0.25rem; }
.v-desc { font-size: 0.82rem; color: #475569; line-height: 1.48; }

.sec-kicker {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin: 0.95rem 0 0.5rem 0;
}

/* Thanh tien do nhanh Text / Image */
.b-row { margin-bottom: 0.7rem; }
.b-row:last-child { margin-bottom: 0; }
.b-top { display: flex; justify-content: space-between; align-items: baseline; font-size: 0.86rem; margin-bottom: 0.28rem; }
.b-name { font-weight: 600; color: #1E293B; }
.b-val { font-weight: 700; color: #0F172A; font-variant-numeric: tabular-nums; }
.b-val-na { font-weight: 700; color: #64748B; font-size: 0.83rem; }
.b-track { width: 100%; height: 7px; background: #F1F5F9; border-radius: 999px; overflow: hidden; }
.b-fill { height: 100%; border-radius: 999px; }

/* Thanh phan bo 3 doan kieu GPTZero */
.seg-track {
    display: flex;
    width: 100%;
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
    background: #E2E8F0;
    margin-bottom: 0.4rem;
}
.seg-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: #475569;
    font-variant-numeric: tabular-nums;
}

/* The nhan Task 2 */
.badge-row { display: flex; flex-wrap: wrap; gap: 0.42rem; }
.badge {
    display: inline-block;
    padding: 0.26rem 0.66rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid;
}
.badge-warn { background: #FFF7ED; color: #9A3412; border-color: #FDBA74; }
.badge-ok { background: #ECFDF5; color: #065F46; border-color: #6EE7B7; }
.badge-off { background: #F8FAFC; color: #94A3B8; border-color: #E2E8F0; }

/* Luoi tinh nang 2x2 o trang thai cho (can doi, khong lap chu) */
.idle-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.65rem;
}
.idle-tile {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.75rem 0.85rem;
}
.idle-tile-title { font-size: 0.84rem; font-weight: 700; color: #0F172A; margin-bottom: 0.2rem; }
.idle-tile-desc { font-size: 0.78rem; color: #64748B; line-height: 1.45; }

.zone-row { display: flex; gap: 0.45rem; flex-wrap: wrap; margin-top: 0.45rem; }
.zone-pill {
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.24rem 0.62rem;
    border-radius: 999px;
    border: 1px solid;
}

/* The cau noi bat, ly do & cau hoi van dap */
.sent-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid;
    border-radius: 10px;
    padding: 0.72rem 0.9rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.sent-quote { font-size: 0.86rem; color: #1E293B; line-height: 1.52; margin-bottom: 0.35rem; }
.sent-meta { font-size: 0.76rem; color: #64748B; display: flex; justify-content: space-between; gap: 0.5rem; flex-wrap: wrap; }

.reason-list { margin: 0.2rem 0 0 0; padding-left: 1.1rem; color: #334155; font-size: 0.86rem; line-height: 1.6; }
.reason-list li { margin-bottom: 0.42rem; }

.q-item { display: flex; gap: 0.65rem; align-items: flex-start; margin-bottom: 0.68rem; font-size: 0.87rem; color: #1E293B; line-height: 1.52; }
.q-item:last-child { margin-bottom: 0; }
.q-num {
    flex-shrink: 0;
    width: 22px;
    height: 22px;
    border-radius: 999px;
    background: #1E3A8A;
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 1px;
}

.note-strip {
    font-size: 0.79rem;
    color: #475569;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    margin-top: 0.85rem;
    line-height: 1.5;
}

/* Khung anh xem truoc dong deu chieu cao */
[data-testid="stImage"] img {
    height: 145px;
    width: 100%;
    object-fit: contain;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 6px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

TASK2_DISPLAY = {
    "Co_van_ban_AI": ("Có văn bản nghi AI", "warn"),
    "Co_anh_AI": ("Có ảnh nghi AI", "warn"),
    "Tu_lam_goc": ("Tự làm gốc", "ok"),
    "Tron_lan_nguoi_AI": ("Trộn lẫn Người & AI", "warn"),
}

ALERT_META = {
    0: (
        "Thiên về Tự viết",
        "#0F766E",
        "vb-low",
        "Mức cảnh báo Thấp (LinearSVC — Task 3). Ít dấu hiệu bất thường, giảng viên có thể chấm bình thường.",
    ),
    1: (
        "Pha trộn Người & AI",
        "#B45309",
        "vb-mid",
        "Mức cảnh báo Trung bình (LinearSVC — Task 3). Có dấu hiệu kết hợp tự viết và nội dung sinh tự động.",
    ),
    2: (
        "Nghi vấn nội dung AI cao",
        "#C2410C",
        "vb-high",
        "Mức cảnh báo Cao (LinearSVC — Task 3). Khuyến nghị đối chiếu các câu tô màu và trao đổi vấn đáp.",
    ),
}

# Ho so 3 cum thu duoc tu 03_3_kmeans_plus_plus.ipynb (da kiem chung tren train/val/test)
CLUSTER_PROFILES = {
    0: ("Cụm 0 — Nhóm văn phong nghi vấn AI cao", "Tỷ lệ văn bản AI trung bình ~63% trên tập huấn luyện."),
    1: ("Cụm 1 — Nhóm văn phong thiên về tự viết", "Tỷ lệ văn bản AI trung bình thấp nhất (~36% trên tập huấn luyện)."),
    2: ("Cụm 2 — Nhóm văn phong trung gian / pha trộn", "Nằm ở vùng chuyển tiếp Người–AI (~50% trên tập huấn luyện)."),
}

STAT_LABELS_VI = {
    "burstiness": "Burstiness (độ lệch chuẩn câu)",
    "cv_sentence_len": "Biến thiên độ dài câu (CV)",
    "ttr": "Đa dạng từ vựng (TTR)",
    "avg_word_len": "Độ dài từ trung bình",
    "avg_sent_len": "Độ dài câu trung bình",
    "ai_connector_density": "Mật độ từ nối mẫu AI",
    "punct_ratio": "Tỷ lệ dấu câu",
    "hapax_ratio": "Tỷ lệ từ xuất hiện 1 lần",
}

DEMO_SAMPLE_HUMAN = (
    "Trong bài thực hành này, em thử so sánh hai thuật toán cây quyết định và rừng ngẫu nhiên trên bộ dữ liệu "
    "điểm học phần của sinh viên năm ba. Lúc mới chạy thử, em để độ sâu cây không giới hạn nên kết quả trên tập "
    "huấn luyện gần như đúng hết nhưng sang tập kiểm tra lại giảm khá mạnh.\n\n"
    "Sau đó em giới hạn độ sâu xuống 6 tầng thì mô hình ổn định hơn rõ rệt mà chạy chưa tới một giây trên laptop. "
    "Tiêu chí Gini tính nhanh hơn Entropy một chút còn độ chính xác hai bên gần tương đương nhau. "
    "Ở bước tiếp theo, em chuẩn hóa dữ liệu rồi chạy thêm SVM tuyến tính để đối chiếu kết quả."
)

DEMO_SAMPLE_AI_MIX = (
    "Trong bối cảnh chuyển đổi số giáo dục hiện nay, trí tuệ nhân tạo đóng vai trò quan trọng trong việc hỗ trợ "
    "giảng viên đánh giá bài tập và theo dõi tiến độ học tập một cách hiệu quả. Bên cạnh đó, việc ứng dụng các "
    "mô hình học máy truyền thống không chỉ giúp tiết kiệm thời gian, mà còn mang lại góc nhìn khách quan hơn "
    "trong quá trình tổng hợp dữ liệu thực nghiệm. Tuy nhiên, không thể phủ nhận rằng các hệ thống tự động vẫn "
    "cần sự kiểm duyệt trực tiếp của con người.\n\n"
    "Ngoài ra, điều này cho thấy việc kết hợp đặc trưng văn bản tiếng Việt và hình ảnh có thể cải thiện đáng kể "
    "chất lượng sàng lọc. Hơn nữa, kết quả là sai số dự đoán giảm rõ rệt so với việc chỉ sử dụng một nhánh dữ liệu "
    "đơn lẻ. Tóm lại, cách tiếp cận đa phương thức mang lại nhiều lợi ích thiết thực cho công tác đào tạo đại học."
)

LOGO_SVG = (
    "<svg width='34' height='34' viewBox='0 0 34 34' fill='none'>"
    "<rect width='34' height='34' rx='9' fill='#1E3A8A'/>"
    "<circle cx='17' cy='17' r='9' stroke='#FFFFFF' stroke-width='2.4' stroke-dasharray='42 15'/>"
    "<path d='M13.5 17.2L16 19.7L21 14.5' stroke='#93C5FD' stroke-width='2.4' "
    "stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)


# ==============================================================================
# 1. Nap 1 lan preprocessor, 4 model vo dich va MobileNetV2 (CPU)
# ==============================================================================
@st.cache_resource(show_spinner="Đang nạp mô hình và bộ tiền xử lý...")
def load_artifacts():
    missing = [
        p.name
        for p in list(config.PREPROCESSOR_PATHS.values()) + list(config.BEST_MODEL_PATHS.values())
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Thiếu file mô hình trong thư mục models/: " + ", ".join(missing)
        )

    preprocessors = {k: joblib.load(p) for k, p in config.PREPROCESSOR_PATHS.items()}
    best_models = {k: joblib.load(p) for k, p in config.BEST_MODEL_PATHS.items()}

    # dung dung MobileNet_V2_Weights.DEFAULT va bo classifier giong 02b_image_features.ipynb
    weights = models.MobileNet_V2_Weights.DEFAULT
    backbone = models.mobilenet_v2(weights=weights)
    backbone.classifier = nn.Identity()
    backbone.eval()
    img_preprocess = weights.transforms()

    return preprocessors, best_models, backbone, img_preprocess


# ==============================================================================
# 2. Tach van ban va hinh anh tu file .docx / .pdf (loc icon < 64x64 px)
# ==============================================================================
def decode_and_filter_image(raw_bytes, seen_hashes):
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest in seen_hashes:
        return None, "duplicate"
    seen_hashes.add(digest)

    try:
        im = Image.open(io.BytesIO(raw_bytes))
        im.load()
        im = im.convert("RGB")
    except Exception:
        return None, "invalid"

    w, h = im.size
    if w < config.MIN_IMG_SIZE or h < config.MIN_IMG_SIZE:
        return None, "small"
    return im, "ok"


def parse_docx_bytes(file_bytes):
    doc = Document(io.BytesIO(file_bytes))
    blocks = []

    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            blocks.append(txt)

    # lay them noi dung trong bang neu bao cao co bang tong hop / so lieu
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" ".join(cells))

    raw_text = "\n\n".join(blocks)

    valid_images = []
    skipped_small = 0
    seen_hashes = set()

    for part in doc.part.package.parts:
        # chi lay anh nhung trong /word/media/ (bo qua /docProps/thumbnail.jpeg cua Word)
        if str(part.partname).startswith("/word/media/") and str(part.content_type).startswith("image/"):
            im, status = decode_and_filter_image(part.blob, seen_hashes)
            if status == "ok":
                valid_images.append(im)
            elif status == "small":
                skipped_small += 1

    return raw_text, valid_images, skipped_small


def parse_pdf_bytes(file_bytes):
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    page_texts = []
    valid_images = []
    skipped_small = 0
    seen_xrefs = set()
    seen_hashes = set()

    try:
        for page in doc:
            txt = page.get_text("text").strip()
            if txt:
                page_texts.append(txt)

            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    extracted = doc.extract_image(xref)
                    raw_bytes = extracted.get("image")
                except Exception:
                    continue
                if not raw_bytes:
                    continue
                im, status = decode_and_filter_image(raw_bytes, seen_hashes)
                if status == "ok":
                    valid_images.append(im)
                elif status == "small":
                    skipped_small += 1
    finally:
        doc.close()

    raw_text = "\n\n".join(page_texts)
    return raw_text, valid_images, skipped_small


# ==============================================================================
# 3. Trich dac trung dung y het luc train & suy luan 4 Task
# ==============================================================================
def extract_multimodal_features(raw_text, valid_images, preprocessors, backbone, img_preprocess):
    # chuan hoa \n -> " " cho dac trung de khop 100% phan phoi tap train (has_newline=0)
    clean_text = normalize_text(raw_text)

    X_tfidf = preprocessors["text_vectorizer"].transform([clean_text])
    X_svd = preprocessors["text_svd"].transform(X_tfidf).astype(np.float32)

    raw_stats = extract_text_stats(clean_text)
    X_stat = preprocessors["text_stat_scaler"].transform(raw_stats.reshape(1, -1)).astype(np.float32)
    X_text = np.hstack([X_svd, X_stat]).astype(np.float32)

    has_image = 1 if len(valid_images) > 0 else 0
    if has_image == 1:
        tensors = [img_preprocess(im) for im in valid_images]
        with torch.no_grad():
            embs = backbone(torch.stack(tensors)).cpu().numpy().astype(np.float32)
        mean_vec = embs.mean(axis=0)
        std_vec = embs.std(axis=0)  # ddof=0: 1 anh cho std = 0.0
        pooled = np.concatenate([mean_vec, std_vec]).reshape(1, -1).astype(np.float32)
        X_img_pca = preprocessors["image_pca"].transform(pooled).astype(np.float32)
        X_image = np.hstack([X_img_pca, np.array([[1.0]], dtype=np.float32)]).astype(np.float32)
    else:
        X_image = np.zeros((1, config.PCA_COMPONENTS + 1), dtype=np.float32)

    X_raw = np.hstack([X_text, X_image]).astype(np.float32)
    X_scaled = preprocessors["final_scaler"].transform(X_raw).astype(np.float32)
    return X_scaled, raw_stats, has_image, clean_text


def run_inference(X_scaled, has_image, best_models):
    # Task 1: hoi quy multi-output, bat buoc clip [0, 100] va dung co has_image goc
    raw_pred1 = best_models["task1"].predict(X_scaled)[0]
    clipped1 = np.clip(raw_pred1, 0.0, 100.0)
    pct_ai_text = float(clipped1[0])

    if has_image == 1:
        pct_ai_image = float(clipped1[1])
        pct_ai_overall = config.TEXT_WEIGHT * pct_ai_text + config.IMAGE_WEIGHT * pct_ai_image
    else:
        pct_ai_image = None
        pct_ai_overall = pct_ai_text

    # Task 2: multi-label 4 nhan, ep Co_anh_AI = 0 neu has_image == 0
    pred2 = best_models["task2"].predict(X_scaled)[0].astype(int)
    img_lbl_idx = config.TASK2_LABELS.index("Co_anh_AI")
    if has_image == 0:
        pred2[img_lbl_idx] = 0
    task2_flags = dict(zip(config.TASK2_LABELS, pred2.tolist()))

    # Task 3: phan muc canh bao truc tiep (0=Thap, 1=Trung binh, 2=Cao)
    alert_level = int(best_models["task3"].predict(X_scaled)[0])

    # Task 4: cum phong cach (Pipeline PCA(3) -> K-Means++ k=3)
    cluster_id = int(best_models["task4"].predict(X_scaled)[0])

    return {
        "pct_ai_text": pct_ai_text,
        "pct_ai_image": pct_ai_image,
        "pct_ai_overall": pct_ai_overall,
        "task2_flags": task2_flags,
        "alert_level": alert_level,
        "cluster_id": cluster_id,
    }


def pct_color(pct):
    if pct < 20.0:
        return "#0F766E"
    if pct <= 60.0:
        return "#D97706"
    return "#EA580C"


def build_donut_svg(pct, color, idle=False):
    radius = 33
    circ = 2.0 * np.pi * radius
    if idle:
        return (
            f"<svg width='82' height='82' viewBox='0 0 82 82' style='flex-shrink:0;'>"
            f"<circle cx='41' cy='41' r='{radius}' fill='none' stroke='#E2E8F0' stroke-width='7' stroke-dasharray='6 6'/>"
            f"<text x='41' y='40' text-anchor='middle' font-size='15' font-weight='800' fill='#94A3B8'>--%</text>"
            f"<text x='41' y='53' text-anchor='middle' font-size='9' font-weight='600' fill='#94A3B8'>AI</text>"
            f"</svg>"
        )
    filled = circ * (max(0.0, min(100.0, pct)) / 100.0)
    return (
        f"<svg width='82' height='82' viewBox='0 0 82 82' style='flex-shrink:0;'>"
        f"<circle cx='41' cy='41' r='{radius}' fill='none' stroke='#FFFFFF' stroke-width='8'/>"
        f"<circle cx='41' cy='41' r='{radius}' fill='none' stroke='{color}' stroke-width='8' "
        f"stroke-linecap='round' stroke-dasharray='{filled:.1f} {circ:.1f}' "
        f"transform='rotate(-90 41 41)'/>"
        f"<text x='41' y='40' text-anchor='middle' font-size='15' font-weight='800' fill='#0F172A'>{pct:.0f}%</text>"
        f"<text x='41' y='53' text-anchor='middle' font-size='9' font-weight='600' fill='#64748B'>AI</text>"
        f"</svg>"
    )


# ==============================================================================
# 4. Highlight cau nghi van kieu GPTZero, Top cau noi bat, Ly do & Van dap
# ==============================================================================
def analyze_sentences(raw_text, mean_sent_len, enable_highlight=True):
    paragraphs = [p.strip() for p in raw_text.splitlines() if p.strip()]
    if not paragraphs:
        return "<div class='gz-reader'>Không tìm thấy văn bản để phân tích.</div>", 0, 0, 0, []

    html_paragraphs = []
    scored_items = []
    n_total = 0
    n_mid = 0
    n_high = 0

    for para in paragraphs:
        sents = split_sentences_vi(para)
        rendered_sents = []
        for s in sents:
            n_total += 1
            score, reasons = score_sentence_suspicion(s, mean_sent_len)
            safe_s = html.escape(s)
            if score >= 0.60:
                n_high += 1
                scored_items.append((score, "high", s, reasons))
                if enable_highlight:
                    tip = html.escape(f"Điểm nghi vấn {score:.2f}: " + "; ".join(reasons))
                    rendered_sents.append(f"<span class='hl-high' title='{tip}'>{safe_s}</span>")
                else:
                    rendered_sents.append(safe_s)
            elif score >= 0.35:
                n_mid += 1
                scored_items.append((score, "mid", s, reasons))
                if enable_highlight:
                    tip = html.escape(f"Điểm nghi vấn {score:.2f}: " + "; ".join(reasons))
                    rendered_sents.append(f"<span class='hl-mid' title='{tip}'>{safe_s}</span>")
                else:
                    rendered_sents.append(safe_s)
            else:
                rendered_sents.append(safe_s)
        html_paragraphs.append("<p>" + " ".join(rendered_sents) + "</p>")

    scored_items.sort(key=lambda item: item[0], reverse=True)
    reader_html = "<div class='gz-reader'>" + "".join(html_paragraphs) + "</div>"
    return reader_html, n_total, n_mid, n_high, scored_items


# Giu ten ham build_highlighted_html de tuong thich bo kiem thu tu dong
def build_highlighted_html(raw_text, mean_sent_len):
    reader_html, n_total, n_mid, n_high, _ = analyze_sentences(raw_text, mean_sent_len, enable_highlight=True)
    return reader_html, n_total, n_mid, n_high


def build_suspicion_reasons(clean_text, raw_stats, result, has_image, n_images, skipped_small, n_mid, n_high):
    stat_map = dict(zip(TEXT_STAT_NAMES, raw_stats.tolist()))
    reasons = []

    lower_txt = clean_text.lower()
    matched_connectors = [p for p in VI_AI_CONNECTORS if p in lower_txt]
    if stat_map["ai_connector_density"] >= 0.015 or len(matched_connectors) >= 3:
        sample_c = ", ".join(f'"{c}"' for c in matched_connectors[:5])
        reasons.append(
            f"Mật độ cụm từ nối khuôn mẫu AI cao ({stat_map['ai_connector_density']:.3f}); "
            f"gặp các cụm: {sample_c}."
        )
    else:
        reasons.append(
            f"Mật độ cụm từ nối khuôn mẫu AI ở mức thấp ({stat_map['ai_connector_density']:.3f})."
        )

    if stat_map["cv_sentence_len"] < 0.35:
        reasons.append(
            f"Độ biến thiên độ dài câu thấp (Burstiness = {stat_map['burstiness']:.1f}, "
            f"CV = {stat_map['cv_sentence_len']:.2f}) — nhịp câu khá đều."
        )
    else:
        reasons.append(
            f"Độ biến thiên độ dài câu tự nhiên (Burstiness = {stat_map['burstiness']:.1f}, "
            f"CV = {stat_map['cv_sentence_len']:.2f})."
        )

    if stat_map["ttr"] < 0.38:
        reasons.append(
            f"Đa dạng từ vựng thấp (TTR = {stat_map['ttr']:.2f}, Hapax = {stat_map['hapax_ratio']:.2f})."
        )

    if n_high > 0 or n_mid > 0:
        reasons.append(
            f"Phát hiện {n_high} câu nghi vấn cao và {n_mid} câu nghi vấn vừa ở mức câu."
        )

    if has_image == 1:
        extra = f" (đã lọc {skipped_small} icon/logo < {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px)" if skipped_small else ""
        reasons.append(
            f"Trích xuất {n_images} ảnh hợp lệ{extra}; ước lượng nhánh ảnh đạt {result['pct_ai_image']:.1f}% AI."
        )
    else:
        extra = f" sau khi lọc {skipped_small} icon nhỏ" if skipped_small else ""
        reasons.append(
            f"Không có ảnh hợp lệ{extra} — hệ thống chỉ đánh giá nhánh văn bản (Không có ảnh (N/A))."
        )

    return reasons


def generate_oral_questions(result, has_image):
    flags = result["task2_flags"]
    questions = []

    if flags["Co_van_ban_AI"] == 1:
        questions.append(
            "Em hãy tóm tắt lại bằng lời của mình luận điểm chính ở các câu được tô màu cam/vàng, "
            "và giải thích vì sao em chọn cách lập luận đó?"
        )
    if has_image == 1 and flags["Co_anh_AI"] == 1:
        questions.append(
            "Các hình minh họa hoặc sơ đồ trong báo cáo do em tự vẽ bằng công cụ nào hay lấy từ nguồn nào? "
            "Em hãy giải thích các thành phần chính trong hình."
        )
    if flags["Tron_lan_nguoi_AI"] == 1:
        questions.append(
            "Trong bài này, phần nào em tự viết hoàn toàn và phần nào có tham khảo/biên tập lại từ công cụ hỗ trợ? "
            "Em đã đối chiếu số liệu thực tế bằng cách nào?"
        )
    if flags["Tu_lam_goc"] == 1 and not questions:
        questions.append(
            "Bài làm có nhiều tín hiệu tự viết tốt. Em hãy chia sẻ bước khó nhất khi triển khai "
            "và hướng mở rộng nếu có thêm thời gian?"
        )

    fallback = [
        "Nếu thay đổi giả thiết hoặc tập dữ liệu ở phần phương pháp, kết quả báo cáo sẽ thay đổi ra sao?",
        "Em hãy nêu nguồn tài liệu tham khảo cốt lõi nhất giúp em hoàn thiện phần trình bày này.",
    ]
    for q in fallback:
        if len(questions) >= 3:
            break
        if q not in questions:
            questions.append(q)

    return questions[:3]


# ==============================================================================
# 5. Giao dien chinh kieu GPTZero (can giua, 2 cot can doi, khong sidebar thua)
# ==============================================================================
preprocessors, best_models, backbone, img_preprocess = load_artifacts()

if "pasted_text" not in st.session_state:
    st.session_state["pasted_text"] = ""
if "text_analyzed" not in st.session_state:
    st.session_state["text_analyzed"] = False
if "sample_label" not in st.session_state:
    st.session_state["sample_label"] = "Văn bản nhập trực tiếp"


def set_demo_sample(sample_text, label):
    st.session_state["pasted_text"] = sample_text
    st.session_state["sample_label"] = label
    st.session_state["text_analyzed"] = True


def clear_demo_text():
    st.session_state["pasted_text"] = ""
    st.session_state["sample_label"] = "Văn bản nhập trực tiếp"
    st.session_state["text_analyzed"] = False

# Thanh thuong hieu tren cung + nut xem cau hinh mo hinh dang popover gon
nav_left, nav_btn = st.columns([6.2, 1.15], vertical_alignment="center")
with nav_left:
    st.markdown(
        "<div class='gz-nav' style='margin-bottom:0;'>"
        "<div class='gz-brand'>"
        + LOGO_SVG
        + "<div class='gz-brand-text'>"
        "<span class='gz-brand-title'>AI Detector</span>"
        "<span class='gz-brand-sub'>Sàng lọc báo cáo học thuật đa phương thức (Văn bản tiếng Việt &amp; Hình ảnh)</span>"
        "</div></div>"
        "<div class='gz-nav-right'>"
        "<span class='gz-chip'>Offline CPU</span>"
        "<span class='gz-chip-muted'>Human-in-the-loop</span>"
        "</div></div>",
        unsafe_allow_html=True,
    )
with nav_btn:
    with st.popover("Mô hình", width="stretch"):
        st.markdown("**4 mô hình vô địch (Offline CPU)**")
        st.markdown(
            "- **Task 1 (`% AI`):** Ridge (`alpha=0.1`)\n"
            "- **Task 2 (4 nhãn):** LinearSVC MultiOutput\n"
            "- **Task 3 (Cảnh báo):** LinearSVC (`C=0.1`)\n"
            "- **Task 4 (Cụm):** PCA(3) + K-Means++ (`k=3`)\n"
            "- **Ảnh:** MobileNetV2 (`[mean, std]`) + PCA(64)"
        )
        st.caption(
            f"Tự lọc bỏ icon/logo < {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px "
            "và loại ảnh thumbnail ẩn của Word."
        )

st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

# Bo cuc 2 cot can doi (62% trai / 38% phai)
col_left, col_right = st.columns([1.6, 1.0], gap="large")

raw_text = ""
valid_images = []
skipped_small = 0
source_name = ""
parse_s = 0.0
ready_to_run = False
enable_highlight = True

with col_left:
    with st.container(border=True):
        st.markdown(
            "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;'>"
            "<span style='font-size:0.98rem;font-weight:700;color:#0F172A;'>Kiểm tra báo cáo học thuật</span>"
            "<span style='font-size:0.78rem;color:#64748B;'>Dán văn bản hoặc tải file .docx / .pdf</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        pasted = st.text_area(
            "Nội dung báo cáo tiếng Việt",
            key="pasted_text",
            height=225,
            label_visibility="collapsed",
            placeholder="Dán nội dung báo cáo tiếng Việt vào đây để quét ngay, hoặc tải lên file báo cáo .docx / .pdf ở bên dưới...",
        )

        st.markdown("<div class='or-divider'>hoặc tải file báo cáo (.docx / .pdf — tách cả văn bản &amp; ảnh)</div>", unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Kéo thả file báo cáo .docx hoặc .pdf vào đây",
            type=["docx", "pdf"],
            label_visibility="collapsed",
        )

        # Thanh nut hanh dong o chan the giong thanh footer dac trung cua GPTZero
        f1, f2, f3, f4 = st.columns([1.05, 1.05, 0.7, 1.35], vertical_alignment="center")
        f1.button(
            "Mẫu tự viết",
            width="stretch",
            on_click=set_demo_sample,
            args=(DEMO_SAMPLE_HUMAN, "Mẫu demo — Bài tự viết"),
        )
        f2.button(
            "Mẫu nghi AI",
            width="stretch",
            on_click=set_demo_sample,
            args=(DEMO_SAMPLE_AI_MIX, "Mẫu demo — Bài nghi vấn AI"),
        )
        f3.button("Xóa", width="stretch", on_click=clear_demo_text)
        if f4.button("Quét báo cáo", type="primary", width="stretch"):
            if pasted.strip():
                st.session_state["sample_label"] = "Văn bản nhập trực tiếp"
                st.session_state["text_analyzed"] = True
            elif uploaded is None:
                st.warning("Vui lòng dán văn bản tiếng Việt hoặc tải lên file .docx / .pdf trước khi quét.")

        if uploaded is not None:
            source_name = uploaded.name
            file_bytes = uploaded.getvalue()
            t_parse = time.perf_counter()
            if uploaded.name.lower().endswith(".docx"):
                raw_text, valid_images, skipped_small = parse_docx_bytes(file_bytes)
            else:
                raw_text, valid_images, skipped_small = parse_pdf_bytes(file_bytes)
            parse_s = time.perf_counter() - t_parse
            ready_to_run = True
        elif st.session_state["text_analyzed"] and st.session_state["pasted_text"].strip():
            raw_text = st.session_state["pasted_text"].strip()
            valid_images = []
            skipped_small = 0
            source_name = st.session_state["sample_label"]
            parse_s = 0.0
            ready_to_run = True

if ready_to_run:
    if not raw_text.strip():
        with col_left:
            st.error(
                "Không trích xuất được văn bản từ file này (có thể là PDF dạng ảnh scan chưa OCR). "
                "Vui lòng thử file .docx hoặc .pdf có lớp văn bản."
            )
        st.stop()

    t0 = time.perf_counter()
    X_scaled, raw_stats, has_image, clean_text = extract_multimodal_features(
        raw_text, valid_images, preprocessors, backbone, img_preprocess
    )
    result = run_inference(X_scaled, has_image, best_models)
    infer_s = time.perf_counter() - t0

    mean_sent_len = float(raw_stats[TEXT_STAT_NAMES.index("avg_sent_len")])
    reader_html, n_total, n_mid, n_high, scored_items = analyze_sentences(
        raw_text, mean_sent_len, enable_highlight=enable_highlight
    )
    reasons = build_suspicion_reasons(
        clean_text, raw_stats, result, has_image, len(valid_images), skipped_small, n_mid, n_high
    )
    questions = generate_oral_questions(result, has_image)
    n_words = len(clean_text.split())
    n_low = max(0, n_total - n_high - n_mid)

    # ---------------- COT TRAI: GIAY DOC HIGHLIGHT + ANH TRICH XUAT ----------------
    with col_left:
        img_tag = f" · {len(valid_images)} ảnh" if has_image == 1 else " · 0 ảnh"
        st.markdown(
            "<div class='gz-panel'>"
            "<div class='doc-head'>"
            f"<span class='doc-name'>{html.escape(source_name)}</span>"
            f"<span class='doc-stats'>{n_words} từ · {n_total} câu{img_tag} · {(parse_s + infer_s):.2f}s CPU</span>"
            "</div>"
            "<div class='hl-legend'>"
            f"<span><span class='dot' style='background:#EA580C;'></span>Nghi vấn cao ({n_high})</span>"
            f"<span><span class='dot' style='background:#D97706;'></span>Nghi vấn vừa ({n_mid})</span>"
            f"<span><span class='dot' style='background:#CBD5E1;'></span>Ít dấu hiệu ({n_low})</span>"
            "<span style='color:#94A3B8;margin-left:auto;'>Di chuột lên câu tô màu để xem lý do</span>"
            "</div>"
            + reader_html
            + "</div>",
            unsafe_allow_html=True,
        )

        if has_image == 1:
            filter_note = (
                f" · đã lọc {skipped_small} icon < {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px"
                if skipped_small > 0
                else ""
            )
            st.markdown(
                f"<div class='sec-kicker' style='margin-top:0.2rem;'>"
                f"Hình ảnh trích xuất — {len(valid_images)} ảnh hợp lệ{filter_note}"
                f"</div>",
                unsafe_allow_html=True,
            )
            preview_imgs = valid_images[:8]
            img_cols = st.columns(4)
            for idx, im in enumerate(preview_imgs):
                with img_cols[idx % 4]:
                    st.image(im, caption=f"Ảnh {idx + 1} ({im.size[0]}×{im.size[1]})", width="stretch")
            if len(valid_images) > 8:
                st.caption("Hiển thị xem trước 8 ảnh đầu tiên; mô hình đã tính đặc trưng trên toàn bộ ảnh hợp lệ.")

    # ---------------- COT PHAI: BANG KET LUAN & PHAN TICH KIEU GPTZERO ----------------
    with col_right:
        alert_title, alert_color, alert_cls, alert_desc = ALERT_META[result["alert_level"]]
        overall_pct = result["pct_ai_overall"]
        text_pct = result["pct_ai_text"]
        donut_svg = build_donut_svg(overall_pct, pct_color(overall_pct))

        denom = max(n_total, 1)
        p_hi = n_high / denom * 100.0
        p_mi = n_mid / denom * 100.0
        p_lo = max(0.0, 100.0 - p_hi - p_mi)

        if has_image == 1:
            img_pct = result["pct_ai_image"]
            img_branch_html = (
                "<div class='b-row'>"
                f"<div class='b-top'><span class='b-name'>Nhánh hình ảnh ({len(valid_images)} ảnh)</span>"
                f"<span class='b-val'>{img_pct:.1f}%</span></div>"
                f"<div class='b-track'><div class='b-fill' style='width:{img_pct:.1f}%;background:{pct_color(img_pct)};'></div></div>"
                "</div>"
            )
        else:
            img_branch_html = (
                "<div class='b-row'>"
                "<div class='b-top'><span class='b-name'>Nhánh hình ảnh</span>"
                "<span class='b-val-na'>Không có ảnh (N/A)</span></div>"
                "<div class='b-track'><div class='b-fill' style='width:0%;'></div></div>"
                "</div>"
            )

        badges = []
        for key in config.TASK2_LABELS:
            label_vi, tone = TASK2_DISPLAY[key]
            active = result["task2_flags"][key] == 1
            if active:
                cls = "badge-ok" if tone == "ok" else "badge-warn"
                prefix = "CÓ · "
            else:
                cls = "badge-off"
                prefix = "KHÔNG · "
            badges.append(f"<span class='badge {cls}'>{prefix}{label_vi}</span>")

        cl_title, cl_desc = CLUSTER_PROFILES[result["cluster_id"]]

        st.markdown(
            "<div class='gz-panel'>"
            f"<div class='verdict-banner {alert_cls}'>"
            + donut_svg
            + "<div>"
            "<div class='v-kicker'>Kết luận sàng lọc</div>"
            f"<div class='v-title' style='color:{alert_color};'>{alert_title}</div>"
            f"<div class='v-desc'>{alert_desc}</div>"
            "</div></div>"
            "<div class='sec-kicker' style='margin-top:0.2rem;'>Ước lượng đa phương thức (Task 1)</div>"
            "<div class='b-row'>"
            f"<div class='b-top'><span class='b-name'>Nhánh văn bản tiếng Việt</span>"
            f"<span class='b-val'>{text_pct:.1f}%</span></div>"
            f"<div class='b-track'><div class='b-fill' style='width:{text_pct:.1f}%;background:{pct_color(text_pct)};'></div></div>"
            "</div>"
            + img_branch_html
            + "<div class='sec-kicker'>Phân bổ câu đánh dấu</div>"
            "<div class='seg-track'>"
            f"<div style='width:{p_hi:.1f}%;background:#EA580C;'></div>"
            f"<div style='width:{p_mi:.1f}%;background:#F59E0B;'></div>"
            f"<div style='width:{p_lo:.1f}%;background:#E2E8F0;'></div>"
            "</div>"
            "<div class='seg-meta'>"
            f"<span>Cao: {n_high}/{n_total}</span>"
            f"<span>Vừa: {n_mid}/{n_total}</span>"
            f"<span>Bình thường: {n_low}/{n_total}</span>"
            "</div>"
            "<div class='sec-kicker'>Phân loại đa nhãn (Task 2)</div>"
            "<div class='badge-row'>" + "".join(badges) + "</div>"
            "<div class='sec-kicker'>Cụm phong cách (Task 4)</div>"
            f"<div style='font-size:0.86rem;font-weight:700;color:#0F172A;'>{cl_title}</div>"
            f"<div style='font-size:0.8rem;color:#64748B;margin-top:2px;'>{cl_desc}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        rtab_top, rtab_why, rtab_ask = st.tabs(["Câu nổi bật", "Lý do & Chỉ số", "Gợi ý vấn đáp"])

        with rtab_top:
            if scored_items:
                cards = []
                for sc, level, sent_txt, sent_reasons in scored_items[:5]:
                    border_c = "#EA580C" if level == "high" else "#D97706"
                    lvl_txt = "Nghi vấn cao" if level == "high" else "Nghi vấn vừa"
                    short_q = sent_txt if len(sent_txt) <= 175 else sent_txt[:172] + "..."
                    reason_str = "; ".join(sent_reasons)
                    cards.append(
                        f"<div class='sent-card' style='border-left-color:{border_c};'>"
                        f"<div class='sent-quote'>\"{html.escape(short_q)}\"</div>"
                        f"<div class='sent-meta'>"
                        f"<span><strong>{lvl_txt} ({sc:.2f})</strong></span>"
                        f"<span>{html.escape(reason_str)}</span>"
                        f"</div></div>"
                    )
                st.markdown("".join(cards), unsafe_allow_html=True)
            else:
                st.markdown(
                    "<div class='gz-panel' style='font-size:0.86rem;color:#475569;'>"
                    "Không có câu nào vượt ngưỡng nghi vấn (&ge; 0.35). Cấu trúc câu trong bài khá tự nhiên."
                    "</div>",
                    unsafe_allow_html=True,
                )

        with rtab_why:
            reason_items = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
            st.markdown(
                "<div class='gz-panel'>"
                "<div class='sec-kicker' style='margin-top:0;'>Tín hiệu phát hiện</div>"
                f"<ul class='reason-list'>{reason_items}</ul>"
                "</div>",
                unsafe_allow_html=True,
            )
            df_stats = pd.DataFrame({
                "Chỉ số hành văn": [STAT_LABELS_VI[k] for k in TEXT_STAT_NAMES],
                "Giá trị": [round(float(v), 4) for v in raw_stats],
            })
            st.dataframe(df_stats, width="stretch", hide_index=True)

        with rtab_ask:
            q_items = "".join(
                f"<div class='q-item'><span class='q-num'>{idx}</span><span>{html.escape(q)}</span></div>"
                for idx, q in enumerate(questions, start=1)
            )
            st.markdown(
                "<div class='gz-panel'>"
                "<div class='sec-kicker' style='margin-top:0;'>Câu hỏi trao đổi nhanh với sinh viên</div>"
                f"{q_items}"
                "<div class='note-strip'>"
                "<strong>Lưu ý Human-in-the-loop:</strong> Kết quả chỉ mang tính chất sàng lọc hỗ trợ giảng viên, "
                "không dùng để tự động kết luận hay kỷ luật sinh viên."
                "</div></div>",
                unsafe_allow_html=True,
            )
else:
    # Trang thai cho sach se, can doi 2 cot giong GPTZero truoc khi bam Scan
    with col_right:
        idle_donut = build_donut_svg(0.0, "#94A3B8", idle=True)
        st.markdown(
            "<div class='gz-panel'>"
            "<div class='verdict-banner vb-idle'>"
            + idle_donut
            + "<div>"
            "<div class='v-kicker'>Trạng thái phân tích</div>"
            "<div class='v-title' style='color:#0F172A;'>Chờ tải báo cáo</div>"
            "<div class='v-desc'>Dán văn bản, tải file .docx / .pdf bên trái hoặc bấm <strong>Mẫu nghi AI</strong> để xem ngay kết quả sàng lọc.</div>"
            "</div></div>"
            "<div class='sec-kicker' style='margin-top:0.2rem;'>Thang phân mức cảnh báo</div>"
            "<div class='zone-row'>"
            "<span class='zone-pill' style='background:#F0FDFA;color:#0F766E;border-color:#99F6E4;'>Thấp (&lt; 20%)</span>"
            "<span class='zone-pill' style='background:#FFFBEB;color:#B45309;border-color:#FDE68A;'>Trung bình (20–60%)</span>"
            "<span class='zone-pill' style='background:#FFF7ED;color:#C2410C;border-color:#FDBA74;'>Cao (&gt; 60%)</span>"
            "</div>"
            "<div class='sec-kicker'>Kết quả sẽ hiển thị</div>"
            "<div class='idle-grid'>"
            "<div class='idle-tile'><div class='idle-tile-title'>Đa phương thức</div>"
            "<div class='idle-tile-desc'>Tách riêng % AI nhánh văn bản tiếng Việt và nhánh hình ảnh.</div></div>"
            "<div class='idle-tile'><div class='idle-tile-title'>Đánh dấu từng câu</div>"
            "<div class='idle-tile-desc'>Tô màu cam/vàng các câu nghi vấn kèm lý do cụ thể.</div></div>"
            "<div class='idle-tile'><div class='idle-tile-title'>4 nhãn &amp; Cụm phong cách</div>"
            "<div class='idle-tile-desc'>Phân loại đa nhãn kết hợp phân cụm phong cách viết.</div></div>"
            "<div class='idle-tile'><div class='idle-tile-title'>Gợi ý vấn đáp</div>"
            "<div class='idle-tile-desc'>Đề xuất 2–3 câu hỏi để giảng viên trao đổi trực tiếp.</div></div>"
            "</div>"
            "<div class='note-strip'>"
            "<strong>Human-in-the-loop:</strong> Công cụ chỉ hỗ trợ sàng lọc nhanh, chạy hoàn toàn offline trên CPU."
            "</div></div>",
            unsafe_allow_html=True,
        )
