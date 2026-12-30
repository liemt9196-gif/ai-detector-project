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
# Cau hinh trang & giao dien web san pham thuc te kieu GPTZero
# ==============================================================================
st.set_page_config(
    page_title="AI Detector — Kiểm tra nội dung AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
/* An toan bo thanh dieu khien mac dinh cua Streamlit de giong website that */
[data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="collapsedControl"], [data-testid="stSidebar"] { display: none !important; }
[data-testid="stHeader"] { background: rgba(244, 246, 249, 0.85) !important; height: 2.2rem !important; }

[data-testid="stAppViewContainer"] {
    background-color: #F4F6F9;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
}
.block-container {
    padding-top: 2.1rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1220px !important;
}

/* Thanh header web gon gang */
.web-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.8rem 1.35rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    margin-bottom: 1.2rem;
}
.web-brand { display: flex; align-items: center; gap: 0.75rem; }
.web-brand-title {
    font-size: 1.15rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.web-brand-sub { font-size: 0.8rem; color: #64748B; margin-top: 1px; }
.web-nav-meta {
    font-size: 0.78rem;
    font-weight: 600;
    color: #475569;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    padding: 0.3rem 0.78rem;
    border-radius: 999px;
}

/* Dong bo the trai va the phai thanh 1 ngon ngu thiet ke nhat quan */
[data-testid="stVerticalBlockBorderWrapper"],
.st-key-input_card > div {
    background: #FFFFFF !important;
    border-radius: 16px !important;
}
.st-key-input_card {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    padding: 0.95rem 1.15rem !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.03) !important;
    margin-bottom: 1rem !important;
}
.web-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.3rem 1.45rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.03);
    margin-bottom: 1rem;
}
.img-detail-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
}
.img-detail-table th {
    text-align: left;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    padding: 0 0.35rem 0.5rem 0.35rem;
    border-bottom: 1px solid #E2E8F0;
}
.img-detail-table td {
    padding: 0.55rem 0.35rem;
    border-bottom: 1px solid #F1F5F9;
    vertical-align: middle;
    color: #0F172A;
}
.img-detail-table tr:last-child td { border-bottom: none; }
.img-tbl-sub { font-size: 0.72rem; color: #64748B; margin-top: 1px; }
.img-status-chip {
    display: inline-block;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 700;
    white-space: nowrap;
}

/* O nhap van ban & khung keo tha file */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 0.9rem 1rem !important;
    font-size: 0.95rem !important;
    line-height: 1.7 !important;
    color: #0F172A !important;
}
.stTextArea textarea:focus {
    border-color: #1E3A8A !important;
    box-shadow: 0 0 0 2px rgba(30, 58, 138, 0.12) !important;
}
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
[data-testid="stFileUploader"] button { border-radius: 8px !important; font-weight: 600 !important; }
.stButton > button {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    padding: 0.42rem 0.9rem !important;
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

/* Giay doc van ban highlight */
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
.web-reader {
    font-size: 0.98rem;
    line-height: 1.92;
    color: #1E293B;
    max-height: 540px;
    overflow-y: auto;
    padding-right: 0.4rem;
}
.web-reader p { margin: 0 0 1rem 0; }
.web-reader p:last-child { margin-bottom: 0; }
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

/* Bang ket qua ben phai */
.verdict-box {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem 1.05rem;
    border-radius: 12px;
    border: 1px solid;
    margin-bottom: 1rem;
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

.b-row { margin-bottom: 0.7rem; }
.b-row:last-child { margin-bottom: 0; }
.b-top { display: flex; justify-content: space-between; align-items: baseline; font-size: 0.86rem; margin-bottom: 0.28rem; }
.b-name { font-weight: 600; color: #1E293B; }
.b-val { font-weight: 700; color: #0F172A; font-variant-numeric: tabular-nums; }
.b-val-na { font-weight: 700; color: #64748B; font-size: 0.83rem; }
.b-track { width: 100%; height: 7px; background: #F1F5F9; border-radius: 999px; overflow: hidden; }
.b-fill { height: 100%; border-radius: 999px; }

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

/* Luoi tinh nang 2x2 o man hinh cho */
.idle-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.6rem;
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

.footer-note {
    text-align: center;
    font-size: 0.78rem;
    color: #94A3B8;
    margin-top: 1.1rem;
}

/* Khung anh xem truoc dong deu chieu cao + the diem tung anh */
[data-testid="stImage"] img {
    height: 175px;
    width: 100%;
    object-fit: contain;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 6px;
}
.img-meta-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.52rem 0.65rem;
    margin-top: -0.35rem;
    margin-bottom: 0.85rem;
}
.img-meta-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.78rem;
    margin-bottom: 0.25rem;
}
.img-meta-name {
    font-weight: 700;
    color: #0F172A;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.img-meta-dim { font-size: 0.73rem; color: #64748B; white-space: nowrap; }
.img-meta-score {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.77rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
    font-variant-numeric: tabular-nums;
}
.img-mini-track {
    width: 100%;
    height: 5px;
    background: #F1F5F9;
    border-radius: 999px;
    overflow: hidden;
}
.img-mini-fill { height: 100%; border-radius: 999px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
DOC_EXTS = (".docx", ".pdf")

IMAGE_VERDICT_META = {
    0: (
        "Khả năng cao là ảnh thật",
        "#0F766E",
        "vb-low",
        "Đặc trưng thị giác tự nhiên, ít dấu hiệu sinh từ mô hình tạo ảnh.",
    ),
    1: (
        "Có dấu hiệu ảnh AI hoặc chỉnh sửa",
        "#B45309",
        "vb-mid",
        "Phát hiện một số đặc trưng thị giác đáng chú ý về kết cấu hoặc ánh sáng.",
    ),
    2: (
        "Khả năng cao là ảnh AI",
        "#C2410C",
        "vb-high",
        "Đặc trưng hình ảnh mang tín hiệu rõ của ảnh sinh tự động.",
    ),
}

TASK2_DISPLAY = {
    "Co_van_ban_AI": ("Văn bản AI", "warn"),
    "Co_anh_AI": ("Hình ảnh AI", "warn"),
    "Tu_lam_goc": ("Nội dung tự viết", "ok"),
    "Tron_lan_nguoi_AI": ("Pha trộn Người & AI", "warn"),
}

ALERT_META = {
    0: (
        "Khả năng cao do người viết",
        "#0F766E",
        "vb-low",
        "Nội dung có nhịp câu tự nhiên và ít dấu hiệu sinh tự động.",
    ),
    1: (
        "Có dấu hiệu pha trộn AI",
        "#B45309",
        "vb-mid",
        "Một số đoạn mang đặc trưng chỉnh sửa hoặc hỗ trợ từ công cụ AI.",
    ),
    2: (
        "Khả năng cao có nội dung AI",
        "#C2410C",
        "vb-high",
        "Phát hiện nhiều tín hiệu đặc trưng của văn bản sinh tự động ở mức cao.",
    ),
}

# Dien giai tu nhien cho 3 nhom phong cach tu mo hinh phan cum
STYLE_PROFILES = {
    0: ("Thiên về văn phong AI", "Cấu trúc câu đều, sử dụng nhiều mẫu liên kết lập luận điển hình."),
    1: ("Thiên về văn phong tự viết", "Độ dài câu linh hoạt và cách diễn đạt đa dạng tự nhiên."),
    2: ("Văn phong trung gian / pha trộn", "Kết hợp đặc điểm giữa diễn đạt tự nhiên và cấu trúc khuôn mẫu."),
}

STAT_LABELS_VI = {
    "burstiness": "Độ biến thiên độ dài câu (Burstiness)",
    "cv_sentence_len": "Hệ số đều nhịp câu (CV)",
    "ttr": "Độ đa dạng từ vựng (TTR)",
    "avg_word_len": "Độ dài từ trung bình",
    "avg_sent_len": "Số từ trung bình mỗi câu",
    "ai_connector_density": "Mật độ cụm từ nối khuôn mẫu",
    "punct_ratio": "Tỷ lệ dấu câu",
    "hapax_ratio": "Tỷ lệ từ dùng duy nhất 1 lần",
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
# 1. Nap 1 lan bo tien xu ly, 4 mo hinh va MobileNetV2 (chay cuc bo CPU)
# ==============================================================================
@st.cache_resource(show_spinner="Đang khởi tạo hệ thống kiểm tra...")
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

    # dung dung MobileNet_V2_Weights.DEFAULT va bo classifier giong luc trich dac trung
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

    # lay them noi dung trong bang neu tai lieu co bang so lieu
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
        # chi lay anh nhung trong /word/media/ de bo qua /docProps/thumbnail.jpeg cua Word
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


def parse_uploaded_images(uploaded_files):
    valid_images = []
    image_names = []
    skipped_small = []
    skipped_invalid = []
    seen_hashes = set()

    for uf in uploaded_files:
        im, status = decode_and_filter_image(uf.getvalue(), seen_hashes)
        if status == "ok":
            valid_images.append(im)
            image_names.append(uf.name)
        elif status == "small":
            skipped_small.append(uf.name)
        elif status == "invalid":
            skipped_invalid.append(uf.name)

    return valid_images, image_names, skipped_small, skipped_invalid


# ==============================================================================
# 3. Trich dac trung dong bo luc train & suy luan (Text, Image, Multimodal)
# ==============================================================================
def extract_image_embeddings(valid_images, backbone, img_preprocess):
    if not valid_images:
        return None
    tensors = [img_preprocess(im) for im in valid_images]
    with torch.no_grad():
        return backbone(torch.stack(tensors)).cpu().numpy().astype(np.float32)


def extract_multimodal_features(
    raw_text, valid_images, preprocessors, backbone, img_preprocess, embs=None
):
    # chuan hoa \n -> " " cho dac trung de khop phan phoi tap train
    clean_text = normalize_text(raw_text)

    X_tfidf = preprocessors["text_vectorizer"].transform([clean_text])
    X_svd = preprocessors["text_svd"].transform(X_tfidf).astype(np.float32)

    raw_stats = extract_text_stats(clean_text)
    X_stat = preprocessors["text_stat_scaler"].transform(raw_stats.reshape(1, -1)).astype(np.float32)
    X_text = np.hstack([X_svd, X_stat]).astype(np.float32)

    has_image = 1 if len(valid_images) > 0 else 0
    if has_image == 1:
        if embs is None:
            embs = extract_image_embeddings(valid_images, backbone, img_preprocess)
        mean_vec = embs.mean(axis=0)
        std_vec = embs.std(axis=0)  # ddof=0: 1 anh cho std = 0.0 theo DATA_CONTRACT
        pooled = np.concatenate([mean_vec, std_vec]).reshape(1, -1).astype(np.float32)
        X_img_pca = preprocessors["image_pca"].transform(pooled).astype(np.float32)
        X_image = np.hstack([X_img_pca, np.array([[1.0]], dtype=np.float32)]).astype(np.float32)
    else:
        X_image = np.zeros((1, config.PCA_COMPONENTS + 1), dtype=np.float32)

    X_raw = np.hstack([X_text, X_image]).astype(np.float32)
    X_scaled = preprocessors["final_scaler"].transform(X_raw).astype(np.float32)
    return X_scaled, raw_stats, has_image, clean_text


def score_individual_images(embs, preprocessors, best_models):
    """Uoc luong % AI va nhan Co_anh_AI cho tung anh rieng le (dung nhanh MobileNetV2 + PCA)."""
    if embs is None or len(embs) == 0:
        return []

    n = len(embs)
    pca = preprocessors["image_pca"]
    scaler = preprocessors["final_scaler"]
    # voi 1 anh don le, dung mean_std cua tap train de tranh lech -11% do std = 0
    mean_std = np.tile(pca.mean_[1280:].astype(np.float32), (n, 1))
    pooled = np.hstack([embs, mean_std]).astype(np.float32)
    X_img_pca = pca.transform(pooled).astype(np.float32)
    X_img = np.hstack([X_img_pca, np.ones((n, 1), dtype=np.float32)])
    X_raw = np.hstack([np.zeros((n, 72), dtype=np.float32), X_img])
    X_scaled = scaler.transform(X_raw).astype(np.float32)
    # dat 72 chieu van ban ve trung binh chuan hoa (0.0) de khong gay nhieu sang nhanh anh
    X_scaled[:, :72] = 0.0

    pct_arr = np.clip(best_models["task1"].predict(X_scaled)[:, 1], 0.0, 100.0)
    img_lbl_idx = config.TASK2_LABELS.index("Co_anh_AI")
    flag_arr = best_models["task2"].predict(X_scaled)[:, img_lbl_idx].astype(int)

    return [
        {"pct_ai": float(pct_arr[i]), "co_anh_ai": int(flag_arr[i])}
        for i in range(n)
    ]


def run_image_only_inference(embs, preprocessors, best_models, per_img_scores=None):
    """Suy luan rieng cho che do chi tai anh (dong bo 100% voi diem tung anh)."""
    if per_img_scores is None:
        per_img_scores = score_individual_images(embs, preprocessors, best_models)

    # trung binh diem tung anh giup tong the va tung the anh luon nhat quan
    pct_ai_image = float(np.mean([item["pct_ai"] for item in per_img_scores]))
    # gan co Co_anh_AI theo nguong 50% (dat ROC-AUC 0.959 tren tap test) de tranh lech giua bieu do va nhan
    co_anh_ai = int(any(item["pct_ai"] >= 50.0 for item in per_img_scores) or pct_ai_image >= 50.0)

    if pct_ai_image < 35.0:
        img_level = 0
    elif pct_ai_image <= 60.0:
        img_level = 1
    else:
        img_level = 2

    return {
        "pct_ai_image": pct_ai_image,
        "co_anh_ai": co_anh_ai,
        "img_level": img_level,
    }


def run_inference(X_scaled, has_image, best_models):
    # Task 1: hoi quy multi-output, clip [0, 100] va dung co has_image goc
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

    # Task 3 & Task 4
    alert_level = int(best_models["task3"].predict(X_scaled)[0])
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


def image_pct_color(pct):
    if pct < 35.0:
        return "#0F766E"
    if pct <= 60.0:
        return "#D97706"
    return "#EA580C"


def image_status_label(pct):
    if pct < 35.0:
        return "Ảnh thật"
    if pct <= 60.0:
        return "Nghi vấn"
    return "Nghi ảnh AI"


def image_chip_style(pct):
    if pct < 35.0:
        return "background:#ECFDF5;color:#065F46;"
    if pct <= 60.0:
        return "background:#FFFBEB;color:#B45309;"
    return "background:#FFF7ED;color:#C2410C;"


def render_image_detail_table(valid_images, image_names, per_img_scores):
    rows_html = []
    for idx, im in enumerate(valid_images):
        name = image_names[idx] if idx < len(image_names) else f"Ảnh {idx + 1}"
        short_name = name if len(name) <= 24 else name[:21] + "..."
        sc = per_img_scores[idx]["pct_ai"]
        st_lbl = image_status_label(sc)
        chip_css = image_chip_style(sc)
        rows_html.append(
            "<tr>"
            f"<td><div style='font-weight:600;' title='{html.escape(name)}'>{html.escape(short_name)}</div>"
            f"<div class='img-tbl-sub'>{im.size[0]}×{im.size[1]} px</div></td>"
            f"<td style='text-align:right;font-weight:700;font-variant-numeric:tabular-nums;'>{sc:.1f}%</td>"
            f"<td style='text-align:right;'><span class='img-status-chip' style='{chip_css}'>{st_lbl}</span></td>"
            "</tr>"
        )
    st.markdown(
        "<div class='web-card' style='padding:1rem 1.15rem;'>"
        "<div class='sec-kicker' style='margin-top:0;margin-bottom:0.65rem;'>Chi tiết từng ảnh</div>"
        "<table class='img-detail-table'>"
        "<thead><tr>"
        "<th>Hình ảnh</th>"
        "<th style='text-align:right;'>Tỷ lệ AI</th>"
        "<th style='text-align:right;'>Nhận định</th>"
        "</tr></thead>"
        "<tbody>" + "".join(rows_html) + "</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )


def build_donut_svg(pct, color, idle=False, sub_label="AI"):
    radius = 33
    circ = 2.0 * np.pi * radius
    if idle:
        return (
            f"<svg width='82' height='82' viewBox='0 0 82 82' style='flex-shrink:0;'>"
            f"<circle cx='41' cy='41' r='{radius}' fill='none' stroke='#E2E8F0' stroke-width='7' stroke-dasharray='6 6'/>"
            f"<text x='41' y='40' text-anchor='middle' font-size='15' font-weight='800' fill='#94A3B8'>--%</text>"
            f"<text x='41' y='53' text-anchor='middle' font-size='9' font-weight='600' fill='#94A3B8'>{sub_label}</text>"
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
        f"<text x='41' y='53' text-anchor='middle' font-size='9' font-weight='600' fill='#64748B'>{sub_label}</text>"
        f"</svg>"
    )


def render_image_gallery(valid_images, image_names, per_img_scores, skipped_small_count, image_only=False):
    filter_note = (
        f" · đã bỏ qua {skipped_small_count} biểu tượng nhỏ"
        if skipped_small_count > 0
        else ""
    )
    heading = "Hình ảnh đã kiểm tra" if image_only else "Hình ảnh trong tài liệu"
    st.markdown(
        f"<div class='sec-kicker' style='margin-top:0.25rem;'>"
        f"{heading} ({len(valid_images)} ảnh{filter_note})"
        f"</div>",
        unsafe_allow_html=True,
    )

    preview_limit = 12 if image_only else 8
    shown_imgs = valid_images[:preview_limit]
    n_cols = 2 if (image_only and len(shown_imgs) <= 2) else 3
    cols = st.columns(n_cols)

    for idx, im in enumerate(shown_imgs):
        sc = per_img_scores[idx]["pct_ai"]
        c_hex = image_pct_color(sc)
        st_lbl = image_status_label(sc)
        name = image_names[idx] if idx < len(image_names) else f"Ảnh {idx + 1}"
        with cols[idx % n_cols]:
            st.image(im, width="stretch")
            st.markdown(
                "<div class='img-meta-box'>"
                "<div class='img-meta-top'>"
                f"<span class='img-meta-name' title='{html.escape(name)}'>{html.escape(name)}</span>"
                f"<span class='img-meta-dim'>{im.size[0]}×{im.size[1]}</span>"
                "</div>"
                "<div class='img-meta-score'>"
                f"<span style='color:{c_hex};'>{st_lbl}</span>"
                f"<span style='color:#0F172A;'>{sc:.1f}% AI</span>"
                "</div>"
                "<div class='img-mini-track'>"
                f"<div class='img-mini-fill' style='width:{sc:.1f}%;background:{c_hex};'></div>"
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )

    if len(valid_images) > preview_limit:
        st.caption(f"Hiển thị xem trước {preview_limit}/{len(valid_images)} hình ảnh đầu tiên.")


# ==============================================================================
# 4. Highlight cau nghi van, Top cau noi bat & Tin hieu van phong
# ==============================================================================
def analyze_sentences(raw_text, mean_sent_len):
    paragraphs = [p.strip() for p in raw_text.splitlines() if p.strip()]
    if not paragraphs:
        return "<div class='web-reader'>Không tìm thấy nội dung văn bản để phân tích.</div>", 0, 0, 0, []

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
                tip = html.escape(f"Điểm nghi vấn {score:.2f}: " + "; ".join(reasons))
                rendered_sents.append(f"<span class='hl-high' title='{tip}'>{safe_s}</span>")
            elif score >= 0.35:
                n_mid += 1
                scored_items.append((score, "mid", s, reasons))
                tip = html.escape(f"Điểm nghi vấn {score:.2f}: " + "; ".join(reasons))
                rendered_sents.append(f"<span class='hl-mid' title='{tip}'>{safe_s}</span>")
            else:
                rendered_sents.append(safe_s)
        html_paragraphs.append("<p>" + " ".join(rendered_sents) + "</p>")

    scored_items.sort(key=lambda item: item[0], reverse=True)
    reader_html = "<div class='web-reader'>" + "".join(html_paragraphs) + "</div>"
    return reader_html, n_total, n_mid, n_high, scored_items


# Giu ham build_highlighted_html va generate_oral_questions de tuong thich bo kiem thu tu dong
def build_highlighted_html(raw_text, mean_sent_len):
    reader_html, n_total, n_mid, n_high, _ = analyze_sentences(raw_text, mean_sent_len)
    return reader_html, n_total, n_mid, n_high


def build_suspicion_reasons(clean_text, raw_stats, result, has_image, n_images, skipped_small, n_mid, n_high):
    stat_map = dict(zip(TEXT_STAT_NAMES, raw_stats.tolist()))
    reasons = []

    lower_txt = clean_text.lower()
    matched_connectors = [p for p in VI_AI_CONNECTORS if p in lower_txt]
    if stat_map["ai_connector_density"] >= 0.015 or len(matched_connectors) >= 3:
        sample_c = ", ".join(f'"{c}"' for c in matched_connectors[:5])
        reasons.append(
            f"Xuất hiện nhiều cụm từ nối rập khuôn ({stat_map['ai_connector_density']:.3f}): {sample_c}."
        )
    else:
        reasons.append(
            f"Tần suất cụm từ nối khuôn mẫu ở mức thấp ({stat_map['ai_connector_density']:.3f})."
        )

    if stat_map["cv_sentence_len"] < 0.35:
        reasons.append(
            f"Độ dài câu khá đều nhau (Burstiness = {stat_map['burstiness']:.1f}, "
            f"CV = {stat_map['cv_sentence_len']:.2f}) — đặc trưng thường gặp ở văn bản AI."
        )
    else:
        reasons.append(
            f"Độ dài câu biến thiên tự nhiên (Burstiness = {stat_map['burstiness']:.1f}, "
            f"CV = {stat_map['cv_sentence_len']:.2f})."
        )

    if stat_map["ttr"] < 0.38:
        reasons.append(
            f"Độ đa dạng từ vựng thấp (TTR = {stat_map['ttr']:.2f}, từ dùng 1 lần = {stat_map['hapax_ratio']:.2f})."
        )

    if n_high > 0 or n_mid > 0:
        reasons.append(
            f"Đánh dấu {n_high} câu có khả năng AI cao và {n_mid} câu ở mức trung bình."
        )

    if has_image == 1:
        extra = f" (đã bỏ qua {skipped_small} biểu tượng nhỏ < {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px)" if skipped_small else ""
        reasons.append(
            f"Phân tích {n_images} hình ảnh trong tài liệu{extra}; tỷ lệ ảnh AI ước tính {result['pct_ai_image']:.1f}%."
        )
    else:
        reasons.append(
            "Tài liệu không chứa hình ảnh phù hợp — kết quả được tính riêng trên phần văn bản."
        )

    return reasons


def generate_oral_questions(result, has_image):
    # giu ham cho kiem thu tu dong
    return [
        "Giải thích luận điểm chính bằng lời của bạn ở các đoạn được đánh dấu.",
        "Trình bày nguồn dữ liệu và cách thực hiện các hình minh họa trong bài.",
    ]


# ==============================================================================
# 5. Giao dien chinh kieu website thuc te (gon, sach, khong thuat ngu ky thuat thua)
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


# Thanh header web sach se (chi logo, ten san pham va dinh dang ho tro)
st.markdown(
    "<div class='web-nav'>"
    "<div class='web-brand'>"
    + LOGO_SVG
    + "<div>"
    "<div class='web-brand-title'>AI Detector</div>"
    "<div class='web-brand-sub'>Kiểm tra nội dung AI cho văn bản tiếng Việt và hình ảnh</div>"
    "</div></div>"
    "<span class='web-nav-meta'>Văn bản · Hình ảnh · DOCX · PDF</span>"
    "</div>",
    unsafe_allow_html=True,
)

col_left, col_right = st.columns([1.6, 1.0], gap="large")

raw_text = ""
valid_images = []
image_names = []
skipped_small_count = 0
source_name = ""
parse_s = 0.0
ready_to_run = False
active_mode = "Văn bản & Tài liệu"

with col_left:
    with st.container(border=False, key="input_card"):
        active_mode = st.segmented_control(
            "Chế độ kiểm tra",
            options=["Văn bản & Tài liệu", "Kiểm tra Hình ảnh"],
            default="Văn bản & Tài liệu",
            selection_mode="single",
            required=True,
            label_visibility="collapsed",
            key="check_mode",
        )

        if active_mode == "Kiểm tra Hình ảnh":
            st.markdown(
                "<div style='margin:0.35rem 0 0.55rem 0;'>"
                "<div style='font-size:0.96rem;font-weight:700;color:#0F172A;'>Tải ảnh lên để kiểm tra ảnh AI</div>"
                "<div style='font-size:0.8rem;color:#64748B;'>Hỗ trợ PNG, JPG, JPEG, WEBP · Chọn một hoặc nhiều ảnh cùng lúc</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            direct_imgs = st.file_uploader(
                "Tải lên một hoặc nhiều ảnh (.png, .jpg, .jpeg, .webp)",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key="direct_image_uploader",
            )

            if direct_imgs:
                t_parse = time.perf_counter()
                valid_images, image_names, small_names, bad_names = parse_uploaded_images(direct_imgs)
                skipped_small_count = len(small_names)
                parse_s = time.perf_counter() - t_parse

                if small_names:
                    st.warning(
                        f"Bỏ qua {len(small_names)} ảnh nhỏ hơn {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px: "
                        + ", ".join(small_names[:3])
                    )
                if bad_names:
                    st.warning("Không đọc được tệp ảnh: " + ", ".join(bad_names[:3]))

                if valid_images:
                    source_name = (
                        image_names[0]
                        if len(image_names) == 1
                        else f"{len(image_names)} hình ảnh tải lên"
                    )
                    ready_to_run = True
                else:
                    st.error("Không có hình ảnh hợp lệ nào đủ kích thước tối thiểu 64×64 px để kiểm tra.")
        else:
            pasted = st.text_area(
                "Nội dung văn bản",
                key="pasted_text",
                height=210,
                label_visibility="collapsed",
                placeholder="Dán đoạn văn bản tiếng Việt vào đây để kiểm tra ngay, hoặc kéo thả tệp .docx, .pdf và hình ảnh bên dưới...",
            )

            st.markdown(
                "<div class='or-divider'>hoặc tải tệp (.docx, .pdf) · đính kèm ảnh (.png, .jpg, .webp)</div>",
                unsafe_allow_html=True,
            )

            uploaded_files = st.file_uploader(
                "Tải tệp .docx, .pdf hoặc hình ảnh .png, .jpg, .jpeg, .webp",
                type=["docx", "pdf", "png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key="doc_and_img_uploader",
            )

            f1, f2, f3, f4 = st.columns([1.05, 1.05, 0.7, 1.35], vertical_alignment="center")
            f1.button(
                "Mẫu tự viết",
                width="stretch",
                on_click=set_demo_sample,
                args=(DEMO_SAMPLE_HUMAN, "Mẫu thử — Văn bản tự viết"),
            )
            f2.button(
                "Mẫu nghi AI",
                width="stretch",
                on_click=set_demo_sample,
                args=(DEMO_SAMPLE_AI_MIX, "Mẫu thử — Văn bản nghi AI"),
            )
            f3.button("Xóa", width="stretch", on_click=clear_demo_text)
            if f4.button("Kiểm tra ngay", type="primary", width="stretch"):
                if pasted.strip():
                    st.session_state["sample_label"] = "Văn bản nhập trực tiếp"
                    st.session_state["text_analyzed"] = True
                elif not uploaded_files:
                    st.warning("Vui lòng nhập văn bản hoặc tải tệp .docx, .pdf, hình ảnh trước khi kiểm tra.")

            doc_files = [f for f in (uploaded_files or []) if f.name.lower().endswith(DOC_EXTS)]
            img_files = [f for f in (uploaded_files or []) if f.name.lower().endswith(IMAGE_EXTS)]

            if doc_files:
                doc_f = doc_files[0]
                source_name = doc_f.name
                file_bytes = doc_f.getvalue()
                t_parse = time.perf_counter()
                if doc_f.name.lower().endswith(".docx"):
                    raw_text, doc_imgs, doc_skipped = parse_docx_bytes(file_bytes)
                else:
                    raw_text, doc_imgs, doc_skipped = parse_pdf_bytes(file_bytes)
                valid_images = list(doc_imgs)
                image_names = [f"Ảnh {i + 1}" for i in range(len(doc_imgs))]
                skipped_small_count = doc_skipped

                # neu nguoi dung dinh kem them anh le cung file Word/PDF thi gop luon
                if img_files:
                    extra_imgs, extra_names, small_names, bad_names = parse_uploaded_images(img_files)
                    valid_images.extend(extra_imgs)
                    image_names.extend(extra_names)
                    skipped_small_count += len(small_names)
                    if bad_names:
                        st.warning("Không đọc được tệp ảnh: " + ", ".join(bad_names[:3]))
                parse_s = time.perf_counter() - t_parse
                ready_to_run = True

            elif img_files:
                t_parse = time.perf_counter()
                valid_images, image_names, small_names, bad_names = parse_uploaded_images(img_files)
                skipped_small_count = len(small_names)
                parse_s = time.perf_counter() - t_parse

                if small_names:
                    st.warning(
                        f"Bỏ qua {len(small_names)} ảnh nhỏ hơn {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px: "
                        + ", ".join(small_names[:3])
                    )
                if bad_names:
                    st.warning("Không đọc được tệp ảnh: " + ", ".join(bad_names[:3]))

                if pasted.strip():
                    raw_text = pasted.strip()
                    source_name = (
                        f"Văn bản + {len(valid_images)} ảnh"
                        if valid_images
                        else "Văn bản nhập trực tiếp"
                    )
                    ready_to_run = True
                elif valid_images:
                    source_name = (
                        image_names[0]
                        if len(image_names) == 1
                        else f"{len(image_names)} hình ảnh tải lên"
                    )
                    ready_to_run = True

            elif st.session_state["text_analyzed"] and st.session_state["pasted_text"].strip():
                raw_text = st.session_state["pasted_text"].strip()
                valid_images = []
                image_names = []
                skipped_small_count = 0
                source_name = st.session_state["sample_label"]
                parse_s = 0.0
                ready_to_run = True

has_text = bool(raw_text.strip())
has_uploaded_images = len(valid_images) > 0

if ready_to_run:
    if not has_text and not has_uploaded_images:
        with col_left:
            st.error(
                "Không tìm thấy văn bản hoặc hình ảnh hợp lệ để phân tích. "
                "Vui lòng thử lại với tệp khác."
            )
        st.stop()

    t0 = time.perf_counter()
    embs = extract_image_embeddings(valid_images, backbone, img_preprocess) if has_uploaded_images else None
    per_img_scores = score_individual_images(embs, preprocessors, best_models) if has_uploaded_images else []

    if has_text:
        X_scaled, raw_stats, has_image, clean_text = extract_multimodal_features(
            raw_text, valid_images, preprocessors, backbone, img_preprocess, embs=embs
        )
        result = run_inference(X_scaled, has_image, best_models)
        infer_s = time.perf_counter() - t0

        mean_sent_len = float(raw_stats[TEXT_STAT_NAMES.index("avg_sent_len")])
        reader_html, n_total, n_mid, n_high, scored_items = analyze_sentences(raw_text, mean_sent_len)
        reasons = build_suspicion_reasons(
            clean_text, raw_stats, result, has_image, len(valid_images), skipped_small_count, n_mid, n_high
        )
        n_words = len(clean_text.split())
        n_low = max(0, n_total - n_high - n_mid)

        # ---------------- COT TRAI: VAN BAN HIGHLIGHT + ANH KEM DIEM TUNG ANH ----------------
        with col_left:
            img_tag = f" · {len(valid_images)} ảnh" if has_image == 1 else ""
            st.markdown(
                "<div class='web-card'>"
                "<div class='doc-head'>"
                f"<span class='doc-name'>{html.escape(source_name)}</span>"
                f"<span class='doc-stats'>{n_words} từ · {n_total} câu{img_tag} · {(parse_s + infer_s):.2f}s</span>"
                "</div>"
                "<div class='hl-legend'>"
                f"<span><span class='dot' style='background:#EA580C;'></span>Khả năng AI cao ({n_high})</span>"
                f"<span><span class='dot' style='background:#D97706;'></span>Nghi vấn vừa ({n_mid})</span>"
                f"<span><span class='dot' style='background:#CBD5E1;'></span>Tự nhiên ({n_low})</span>"
                "<span style='color:#94A3B8;margin-left:auto;'>Di chuột vào câu tô màu để xem chi tiết</span>"
                "</div>"
                + reader_html
                + "</div>",
                unsafe_allow_html=True,
            )

            if has_image == 1:
                render_image_gallery(
                    valid_images, image_names, per_img_scores, skipped_small_count, image_only=False
                )

        # ---------------- COT PHAI: BANG KET QUA DA PHUONG THUC ----------------
        with col_right:
            alert_title, alert_color, alert_cls, alert_desc = ALERT_META[result["alert_level"]]
            overall_pct = result["pct_ai_overall"]
            text_pct = result["pct_ai_text"]
            donut_svg = build_donut_svg(overall_pct, pct_color(overall_pct), sub_label="AI")

            denom = max(n_total, 1)
            p_hi = n_high / denom * 100.0
            p_mi = n_mid / denom * 100.0
            p_lo = max(0.0, 100.0 - p_hi - p_mi)

            if has_image == 1:
                img_pct = result["pct_ai_image"]
                img_branch_html = (
                    "<div class='b-row'>"
                    f"<div class='b-top'><span class='b-name'>Hình ảnh ({len(valid_images)} ảnh)</span>"
                    f"<span class='b-val'>{img_pct:.1f}%</span></div>"
                    f"<div class='b-track'><div class='b-fill' style='width:{img_pct:.1f}%;background:{pct_color(img_pct)};'></div></div>"
                    "</div>"
                )
            else:
                img_branch_html = (
                    "<div class='b-row'>"
                    "<div class='b-top'><span class='b-name'>Hình ảnh</span>"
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

            style_title, style_desc = STYLE_PROFILES[result["cluster_id"]]

            st.markdown(
                "<div class='web-card'>"
                f"<div class='verdict-box {alert_cls}'>"
                + donut_svg
                + "<div>"
                "<div class='v-kicker'>Kết quả phân tích</div>"
                f"<div class='v-title' style='color:{alert_color};'>{alert_title}</div>"
                f"<div class='v-desc'>{alert_desc}</div>"
                "</div></div>"
                "<div class='sec-kicker' style='margin-top:0.2rem;'>Tỷ lệ ước lượng theo thành phần</div>"
                "<div class='b-row'>"
                f"<div class='b-top'><span class='b-name'>Văn bản</span>"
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
                f"<span>Tự nhiên: {n_low}/{n_total}</span>"
                "</div>"
                "<div class='sec-kicker'>Phân loại nội dung</div>"
                "<div class='badge-row'>" + "".join(badges) + "</div>"
                "<div class='sec-kicker'>Nhóm văn phong</div>"
                f"<div style='font-size:0.86rem;font-weight:700;color:#0F172A;'>{style_title}</div>"
                f"<div style='font-size:0.8rem;color:#64748B;margin-top:2px;'>{style_desc}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            tab_names = ["Câu nghi vấn nổi bật", "Phân tích văn phong"]
            if has_image == 1:
                tab_names.append("Chi tiết hình ảnh")
            right_tabs = st.tabs(tab_names)

            with right_tabs[0]:
                if scored_items:
                    cards = []
                    for sc, level, sent_txt, sent_reasons in scored_items[:5]:
                        border_c = "#EA580C" if level == "high" else "#D97706"
                        lvl_txt = "Khả năng AI cao" if level == "high" else "Nghi vấn vừa"
                        short_q = sent_txt if len(sent_txt) <= 175 else sent_txt[:172] + "..."
                        reason_str = "; ".join(sent_reasons)
                        cards.append(
                            f"<div class='sent-card' style='border-left-color:{border_c};'>"
                            f"<div class='sent-quote'>\"{html.escape(short_q)}\"</div>"
                            f"<div class='sent-meta'>"
                            f"<span><strong>{lvl_txt} ({int(round(sc * 100))}%)</strong></span>"
                            f"<span>{html.escape(reason_str)}</span>"
                            f"</div></div>"
                        )
                    st.markdown("".join(cards), unsafe_allow_html=True)
                else:
                    st.markdown(
                        "<div class='web-card' style='font-size:0.86rem;color:#475569;'>"
                        "Không phát hiện câu nào nổi bật dấu hiệu sinh tự động. Cách diễn đạt nhìn chung tự nhiên."
                        "</div>",
                        unsafe_allow_html=True,
                    )

            with right_tabs[1]:
                reason_items = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
                st.markdown(
                    "<div class='web-card'>"
                    "<div class='sec-kicker' style='margin-top:0;'>Tín hiệu ghi nhận</div>"
                    f"<ul class='reason-list'>{reason_items}</ul>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                df_stats = pd.DataFrame({
                    "Chỉ số văn phong": [STAT_LABELS_VI[k] for k in TEXT_STAT_NAMES],
                    "Giá trị": [round(float(v), 4) for v in raw_stats],
                })
                st.dataframe(df_stats, width="stretch", hide_index=True)

            if has_image == 1:
                with right_tabs[2]:
                    render_image_detail_table(valid_images, image_names, per_img_scores)
    else:
        # ---------------- CHE DO CHI KIEM TRA HINH ANH (KHONG CO VAN BAN) ----------------
        img_res = run_image_only_inference(embs, preprocessors, best_models, per_img_scores=per_img_scores)
        infer_s = time.perf_counter() - t0

        img_pct = img_res["pct_ai_image"]
        v_title, v_color, v_cls, v_desc = IMAGE_VERDICT_META[img_res["img_level"]]
        donut_svg = build_donut_svg(img_pct, image_pct_color(img_pct), sub_label="Ảnh AI")

        n_imgs = len(valid_images)
        n_img_hi = sum(1 for item in per_img_scores if item["pct_ai"] > 60.0)
        n_img_mid = sum(1 for item in per_img_scores if 35.0 <= item["pct_ai"] <= 60.0)
        n_img_low = n_imgs - n_img_hi - n_img_mid
        p_hi = n_img_hi / n_imgs * 100.0
        p_mi = n_img_mid / n_imgs * 100.0
        p_lo = max(0.0, 100.0 - p_hi - p_mi)

        with col_left:
            st.markdown(
                "<div class='web-card' style='padding:1rem 1.25rem;margin-bottom:0.85rem;'>"
                "<div class='doc-head' style='padding-bottom:0;margin-bottom:0;border-bottom:none;'>"
                f"<span class='doc-name'>{html.escape(source_name)}</span>"
                f"<span class='doc-stats'>{n_imgs} ảnh · {(parse_s + infer_s):.2f}s</span>"
                "</div></div>",
                unsafe_allow_html=True,
            )
            render_image_gallery(
                valid_images, image_names, per_img_scores, skipped_small_count, image_only=True
            )

        with col_right:
            has_ai_img = img_res["co_anh_ai"] == 1
            badge_ai = (
                "<span class='badge badge-warn'>CÓ · Hình ảnh AI</span>"
                if has_ai_img
                else "<span class='badge badge-off'>KHÔNG · Hình ảnh AI</span>"
            )
            badge_real = (
                "<span class='badge badge-ok'>CÓ · Ảnh thật / tự chụp</span>"
                if not has_ai_img
                else "<span class='badge badge-off'>KHÔNG · Ảnh thật / tự chụp</span>"
            )

            st.markdown(
                "<div class='web-card'>"
                f"<div class='verdict-box {v_cls}'>"
                + donut_svg
                + "<div>"
                "<div class='v-kicker'>Kết quả phân tích hình ảnh</div>"
                f"<div class='v-title' style='color:{v_color};'>{v_title}</div>"
                f"<div class='v-desc'>{v_desc}</div>"
                "</div></div>"
                "<div class='sec-kicker' style='margin-top:0.2rem;'>Tỷ lệ ước lượng theo thành phần</div>"
                "<div class='b-row'>"
                f"<div class='b-top'><span class='b-name'>Hình ảnh ({n_imgs} ảnh)</span>"
                f"<span class='b-val'>{img_pct:.1f}%</span></div>"
                f"<div class='b-track'><div class='b-fill' style='width:{img_pct:.1f}%;background:{image_pct_color(img_pct)};'></div></div>"
                "</div>"
                "<div class='b-row'>"
                "<div class='b-top'><span class='b-name'>Văn bản</span>"
                "<span class='b-val-na'>Không có văn bản (N/A)</span></div>"
                "<div class='b-track'><div class='b-fill' style='width:0%;'></div></div>"
                "</div>"
                "<div class='sec-kicker'>Phân bổ mức nghi vấn theo ảnh</div>"
                "<div class='seg-track'>"
                f"<div style='width:{p_hi:.1f}%;background:#EA580C;'></div>"
                f"<div style='width:{p_mi:.1f}%;background:#F59E0B;'></div>"
                f"<div style='width:{p_lo:.1f}%;background:#0F766E;'></div>"
                "</div>"
                "<div class='seg-meta'>"
                f"<span>Nghi AI: {n_img_hi}/{n_imgs}</span>"
                f"<span>Nghi vấn: {n_img_mid}/{n_imgs}</span>"
                f"<span>Ảnh thật: {n_img_low}/{n_imgs}</span>"
                "</div>"
                "<div class='sec-kicker'>Phân loại hình ảnh</div>"
                f"<div class='badge-row'>{badge_ai}{badge_real}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            render_image_detail_table(valid_images, image_names, per_img_scores)
else:
    with col_right:
        is_img_mode = active_mode == "Kiểm tra Hình ảnh"
        idle_donut = build_donut_svg(0.0, "#94A3B8", idle=True, sub_label="Ảnh AI" if is_img_mode else "AI")
        idle_desc = (
            "Tải lên một hoặc nhiều ảnh <strong>PNG, JPG, WEBP</strong> ở khung bên trái để kiểm tra tỷ lệ ảnh AI cho từng ảnh."
            if is_img_mode
            else "Dán văn bản, tải tệp <strong>.docx / .pdf</strong>, đính kèm <strong>ảnh</strong> ở khung bên trái hoặc chọn <strong>Mẫu nghi AI</strong> để xem kết quả ngay."
        )
        zone_pills = (
            "<span class='zone-pill' style='background:#F0FDFA;color:#0F766E;border-color:#99F6E4;'>Ảnh thật (&lt; 35%)</span>"
            "<span class='zone-pill' style='background:#FFFBEB;color:#B45309;border-color:#FDE68A;'>Nghi vấn (35–60%)</span>"
            "<span class='zone-pill' style='background:#FFF7ED;color:#C2410C;border-color:#FDBA74;'>Nghi ảnh AI (&gt; 60%)</span>"
            if is_img_mode
            else "<span class='zone-pill' style='background:#F0FDFA;color:#0F766E;border-color:#99F6E4;'>Tự viết (&lt; 20%)</span>"
            "<span class='zone-pill' style='background:#FFFBEB;color:#B45309;border-color:#FDE68A;'>Pha trộn (20–60%)</span>"
            "<span class='zone-pill' style='background:#FFF7ED;color:#C2410C;border-color:#FDBA74;'>Nghi AI (&gt; 60%)</span>"
        )
        st.markdown(
            "<div class='web-card'>"
            "<div class='verdict-box vb-idle'>"
            + idle_donut
            + "<div>"
            "<div class='v-kicker'>Kết quả phân tích</div>"
            "<div class='v-title' style='color:#0F172A;'>Chưa có nội dung</div>"
            f"<div class='v-desc'>{idle_desc}</div>"
            "</div></div>"
            "<div class='sec-kicker' style='margin-top:0.2rem;'>Thang mức độ đánh giá</div>"
            f"<div class='zone-row'>{zone_pills}</div>"
            "<div class='sec-kicker'>Chi tiết phân tích</div>"
            "<div class='idle-grid'>"
            "<div class='idle-tile'><div class='idle-tile-title'>Văn bản &amp; Hình ảnh</div>"
            "<div class='idle-tile-desc'>Kiểm tra riêng từng ảnh PNG/JPG/WEBP hoặc chấm kết hợp cùng văn bản tiếng Việt.</div></div>"
            "<div class='idle-tile'><div class='idle-tile-title'>Đánh dấu từng câu</div>"
            "<div class='idle-tile-desc'>Tô màu cam/vàng các câu nghi vấn kèm lý do cụ thể khi di chuột.</div></div>"
            "<div class='idle-tile'><div class='idle-tile-title'>Chấm điểm từng ảnh</div>"
            "<div class='idle-tile-desc'>Ước lượng riêng tỷ lệ % AI và nhận định cho từng ảnh tải lên hoặc nhúng trong tài liệu.</div></div>"
            "<div class='idle-tile'><div class='idle-tile-title'>Chỉ số văn phong</div>"
            "<div class='idle-tile-desc'>Thống kê độ biến thiên câu, đa dạng từ vựng và mật độ cụm nối.</div></div>"
            "</div></div>",
            unsafe_allow_html=True,
        )

st.markdown(
    "<div class='footer-note'>"
    "Kết quả phân tích chỉ mang tính chất tham khảo hỗ trợ rà soát, không thay thế việc đánh giá trực tiếp."
    "</div>",
    unsafe_allow_html=True,
)
