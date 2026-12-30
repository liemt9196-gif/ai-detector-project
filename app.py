import hashlib
import html
import io
import time

import joblib
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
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

matplotlib.use("Agg")

# ==============================================================================
# Cau hinh trang & giao dien toi gian GPTZero cho AI-Screen
# ==============================================================================
st.set_page_config(
    page_title="AI-Screen — Sàng lọc nội dung AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* An header, menu, footer va nut deploy mac dinh cua Streamlit */
#MainMenu, footer, header,
[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="collapsedControl"], [data-testid="stSidebar"] {
    display: none !important;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 2.4rem !important;
    max-width: 1260px !important;
}

/* Thanh tab 2 che do sach se */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.4rem;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 1.15rem;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.55rem 0.25rem;
    font-size: 0.94rem;
    font-weight: 600;
    color: #64748B;
}
.stTabs [aria-selected="true"] {
    color: #0F172A !important;
}

/* Thanh dau trang Tab 1 */
.screen-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.72rem 1.05rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    margin-bottom: 1.1rem;
}
.brand-group { display: flex; align-items: center; gap: 0.65rem; }
.brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: #0F172A;
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.8rem;
    font-weight: 800;
    letter-spacing: -0.02em;
}
.brand-name { font-size: 1.04rem; font-weight: 800; color: #0F172A; letter-spacing: -0.02em; }
.source-pill {
    font-size: 0.82rem;
    color: #475569;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
    max-width: 440px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Khung nhap lieu & nut bam */
.stTextArea textarea {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    padding: 0.9rem 1rem !important;
    font-size: 0.94rem !important;
    line-height: 1.68 !important;
    color: #0F172A !important;
}
.stTextArea textarea:focus {
    border-color: #0F172A !important;
    box-shadow: 0 0 0 2px rgba(15, 23, 42, 0.08) !important;
}
[data-testid="stFileUploader"] section {
    background: #F8FAFC !important;
    border: 1px dashed #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 0.85rem 1rem !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: #0F172A !important;
}
.stButton > button {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    padding: 0.42rem 0.95rem !important;
}

/* Panel ket qua ben phai (35%) */
.result-panel {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.25rem 1.3rem;
}
.panel-kicker {
    font-size: 0.73rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.55rem;
}
.score-hero {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.6rem;
    margin-bottom: 0.5rem;
}
.score-big {
    font-size: 2.55rem;
    font-weight: 800;
    line-height: 1.05;
    color: #0F172A;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
}
.lvl-badge {
    display: inline-block;
    padding: 0.24rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    border: 1px solid;
}
.lvl-low { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
.lvl-mid { background: #FFFBEB; color: #B45309; border-color: #FDE68A; }
.lvl-high { background: #FFF7ED; color: #C2410C; border-color: #FDBA74; }
.lvl-idle { background: #FFFFFF; color: #64748B; border-color: #E2E8F0; }

.p-track {
    width: 100%;
    height: 8px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 0.9rem;
}
.p-fill { height: 100%; border-radius: 999px; }

.branch-strip {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.68rem 0.85rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    font-size: 0.83rem;
    color: #334155;
    margin-bottom: 1rem;
    font-variant-numeric: tabular-nums;
}
.branch-strip strong { color: #0F172A; }

.sub-block {
    padding-top: 0.85rem;
    margin-top: 0.85rem;
    border-top: 1px solid #E2E8F0;
}
.chip-wrap { display: flex; flex-wrap: wrap; gap: 0.42rem; }
.tag-chip {
    display: inline-block;
    padding: 0.24rem 0.66rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid;
}
.tag-green { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
.tag-amber { background: #FFFBEB; color: #B45309; border-color: #FDE68A; }
.tag-red { background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }
.tag-neutral { background: #FFFFFF; color: #64748B; border-color: #E2E8F0; }

/* Thanh breakdown 3 doan & trang doc highlight Tab 1 */
.bd-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.85rem;
}
.bd-bar {
    display: flex;
    width: 100%;
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
    background: #F1F5F9;
    margin: 0.45rem 0 0.55rem 0;
}
.bd-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    font-size: 0.8rem;
    color: #475569;
    font-variant-numeric: tabular-nums;
}
.bd-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 0.35rem;
}

.doc-canvas {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    font-size: 0.96rem;
    line-height: 1.92;
    color: #0F172A;
    max-height: 490px;
    overflow-y: auto;
}
.doc-canvas p { margin: 0 0 0.95rem 0; }
.doc-canvas p:last-child { margin-bottom: 0; }
.hl-ai {
    background: rgba(249, 115, 22, 0.16);
    border-bottom: 2px solid #F97316;
    padding: 1px 3px;
    border-radius: 3px;
}
.hl-mix {
    background: rgba(245, 158, 11, 0.18);
    border-bottom: 2px solid #F59E0B;
    padding: 1px 3px;
    border-radius: 3px;
}
.hl-tag {
    font-size: 0.7rem;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    margin-left: 4px;
    vertical-align: middle;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}
.hl-tag-ai { background: #FFEDD5; color: #C2410C; }
.hl-tag-mix { background: #FEF3C7; color: #B45309; }

/* Luoi anh thumbnail Tab 1 (chi ap dung rieng trong tab1_thumbs de khong bop chieu cao bieu do Tab 2) */
.st-key-tab1_thumbs [data-testid="stImage"] img {
    height: 148px;
    width: 100%;
    object-fit: contain;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 5px;
}
.thumb-cap {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.35rem;
    margin-top: -0.35rem;
    margin-bottom: 0.75rem;
    padding: 0.35rem 0.55rem;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    font-size: 0.76rem;
}
.thumb-name {
    color: #334155;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Tab 2: Vector dac trung, bang tom tat, quy trinh ngang, the so lieu */
.feat-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.65rem;
    margin-bottom: 1rem;
}
.feat-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.65rem 0.78rem;
}
.feat-k { font-size: 0.72rem; font-weight: 600; color: #64748B; }
.feat-v {
    font-size: 1.05rem;
    font-weight: 800;
    color: #0F172A;
    margin-top: 0.18rem;
    font-variant-numeric: tabular-nums;
}

.summary-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 1.1rem;
}
.summary-table th {
    text-align: left;
    font-size: 0.73rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    background: #F8FAFC;
    padding: 0.58rem 0.85rem;
    border-bottom: 1px solid #E2E8F0;
}
.summary-table td {
    padding: 0.56rem 0.85rem;
    border-bottom: 1px solid #F1F5F9;
    color: #0F172A;
}
.summary-table tr:last-child td { border-bottom: none; }

.section-label {
    font-size: 0.76rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #475569;
    margin: 0.85rem 0 0.5rem 0;
}

.flow-row {
    display: flex;
    align-items: stretch;
    gap: 0.45rem;
    flex-wrap: nowrap;
    margin-bottom: 0.85rem;
}
.flow-step {
    flex: 1;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
}
.flow-idx { font-size: 0.7rem; font-weight: 800; color: #64748B; }
.flow-title { font-size: 0.84rem; font-weight: 700; color: #0F172A; margin-top: 2px; }
.flow-desc { font-size: 0.75rem; color: #64748B; margin-top: 2px; line-height: 1.4; }
.flow-arrow {
    display: flex;
    align-items: center;
    color: #94A3B8;
    font-weight: 700;
    font-size: 1rem;
    padding: 0 0.1rem;
}

.kpi-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin-bottom: 0.85rem;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.7rem 0.88rem;
}
.kpi-label { font-size: 0.73rem; font-weight: 600; color: #64748B; }
.kpi-val {
    font-size: 1.1rem;
    font-weight: 800;
    color: #0F172A;
    margin-top: 0.18rem;
    font-variant-numeric: tabular-nums;
}
.kpi-sub { font-size: 0.74rem; color: #64748B; margin-top: 2px; }

/* Khoi Quy trinh xu ly tong hop (End-to-End Pipeline 5 buoc o dau Tab 2) */
.e2e-wrap {
    margin-bottom: 0.35rem;
}
.e2e-row {
    display: flex;
    align-items: stretch;
    gap: 0.65rem;
}
.e2e-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.82rem 1rem;
}
.e2e-step-hdr {
    display: flex;
    align-items: center;
    gap: 0.48rem;
    margin-bottom: 0.48rem;
}
.e2e-num {
    font-size: 0.7rem;
    font-weight: 800;
    color: #FFFFFF;
    background: #0F172A;
    padding: 0.1rem 0.44rem;
    border-radius: 5px;
    letter-spacing: 0.03em;
}
.e2e-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: #0F172A;
}
.e2e-harrow {
    display: flex;
    align-items: center;
    justify-content: center;
    color: #94A3B8;
    font-size: 1.15rem;
    font-weight: 700;
    padding: 0 0.05rem;
}
.e2e-varrow {
    text-align: center;
    color: #94A3B8;
    font-size: 1.05rem;
    font-weight: 700;
    line-height: 1.25;
    padding: 0.18rem 0;
}
.e2e-meta-line {
    font-size: 0.82rem;
    color: #334155;
    line-height: 1.5;
}
.e2e-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.42rem;
}
.e2e-pill {
    font-size: 0.76rem;
    color: #334155;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 7px;
    padding: 0.2rem 0.54rem;
    font-variant-numeric: tabular-nums;
}
.e2e-pill strong { color: #0F172A; }
.e2e-note {
    font-size: 0.75rem;
    color: #64748B;
    line-height: 1.4;
}
.e2e-model-list {
    display: flex;
    flex-direction: column;
    gap: 0.36rem;
}
.e2e-model-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.6rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.38rem 0.68rem;
    font-size: 0.8rem;
    font-variant-numeric: tabular-nums;
}
.e2e-model-name { font-weight: 700; color: #0F172A; white-space: nowrap; }
.e2e-model-out { color: #334155; text-align: right; }
.e2e-final-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.85rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.62rem 0.95rem;
}
.e2e-final-score {
    font-size: 1.45rem;
    font-weight: 800;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
}
.e2e-divider {
    border: none;
    border-top: 1px solid #E2E8F0;
    margin: 1.25rem 0 0.95rem 0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
DOC_EXTS = (".docx", ".pdf", ".txt")

# Bang nhan than thien cho Tab 1 (khong dung thuat ngu do an)
ALERT_META = {
    0: ("Thấp", "#10B981", "lvl-low"),
    1: ("Trung bình", "#F59E0B", "lvl-mid"),
    2: ("Cao", "#F97316", "lvl-high"),
}

USER_TRAIT_MAP = {
    "Co_van_ban_AI": ("Văn bản AI", "tag-red"),
    "Co_anh_AI": ("Ảnh AI", "tag-red"),
    "Tu_lam_goc": ("Tự viết gốc", "tag-green"),
    "Tron_lan_nguoi_AI": ("Trộn lẫn", "tag-amber"),
}

STAT_READABLE = {
    "burstiness": "Burstiness",
    "cv_sentence_len": "CV độ dài câu",
    "ttr": "TTR từ vựng",
    "avg_word_len": "Độ dài từ TB",
    "avg_sent_len": "Độ dài câu TB",
    "ai_connector_density": "Mật độ từ nối AI",
    "punct_ratio": "Tỷ lệ dấu câu",
    "hapax_ratio": "Tỷ lệ từ dùng 1 lần",
}

CLUSTER_NAMES = {
    0: "Cụm C1 (Thiên về AI)",
    1: "Cụm C2 (Thiên về tự viết)",
    2: "Cụm C3 (Hỗn hợp / Trộn lẫn)",
}

# Ten de doc cho 137 chieu vector dac trung (64 SVD + 8 stats + 64 PCA anh + 1 has_image)
FEATURE_NAMES_137 = (
    [f"SVD văn bản #{i + 1}" for i in range(config.SVD_COMPONENTS)]
    + [STAT_READABLE[k] for k in TEXT_STAT_NAMES]
    + [f"PCA ảnh #{i + 1}" for i in range(config.PCA_COMPONENTS)]
    + ["Cờ có hình ảnh"]
)


# ==============================================================================
# 1. Nap mo hinh da huan luyen (.joblib), MobileNetV2 va du lieu nen lop hoc
#    (Gan mo hinh that qua config.PREPROCESSOR_PATHS / BEST_MODEL_PATHS / EXTRA_MODEL_PATHS)
# ==============================================================================
@st.cache_resource(show_spinner="Đang khởi tạo hệ thống AI-Screen...")
def load_artifacts():
    missing = [
        p.name
        for p in list(config.PREPROCESSOR_PATHS.values()) + list(config.BEST_MODEL_PATHS.values())
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError("Thiếu tệp mô hình trong models/: " + ", ".join(missing))

    preprocessors = {k: joblib.load(p) for k, p in config.PREPROCESSOR_PATHS.items()}
    best_models = {k: joblib.load(p) for k, p in config.BEST_MODEL_PATHS.items()}

    weights = models.MobileNet_V2_Weights.DEFAULT
    backbone = models.mobilenet_v2(weights=weights)
    backbone.classifier = nn.Identity()
    backbone.eval()
    img_preprocess = weights.transforms()
    return preprocessors, best_models, backbone, img_preprocess


@st.cache_resource(show_spinner="Đang nạp bộ 6 thuật toán...")
def load_extra_models():
    missing = [p.name for p in config.EXTRA_MODEL_PATHS.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu tệp mô hình bổ sung trong models/: " + ", ".join(missing))
    return {k: joblib.load(p) for k, p in config.EXTRA_MODEL_PATHS.items()}


@st.cache_resource(show_spinner=False)
def load_reference_training_data():
    """Nap du lieu nen cua tap huan luyen cho bieu do SVM, K-Means++ va DBSCAN.
    Neu may chua tai features_train.npz, tu dong sinh du lieu nen mau de bieu do van chay on dinh.
    """
    train_npz = config.PROCESSED_DIR / "features_train.npz"
    if train_npz.is_file():
        tr = np.load(train_npz, allow_pickle=False)
        return {
            "X_train": tr["X_scaled"].astype(np.float32),
            "y_task3": tr["y_task3"].astype(np.int64),
            "is_real": True,
        }

    # Du phong du lieu nen mau neu chua co features_train.npz tren may cuc bo
    rng = np.random.default_rng(config.RANDOM_STATE)
    X_syn = rng.normal(0.0, 1.0, size=(300, 137)).astype(np.float32)
    y_syn = rng.integers(0, 3, size=300, dtype=np.int64)
    return {"X_train": X_syn, "y_task3": y_syn, "is_real": False}


# ==============================================================================
# 2. Doc tep dau vao (.docx, .pdf, .txt) va loc anh hop le (>= 64x64 px)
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
    blocks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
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
        # chi lay anh trong /word/media/ de loai bo thumbnail an cua Word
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
                    raw_bytes = doc.extract_image(xref).get("image")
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
    return "\n\n".join(page_texts), valid_images, skipped_small


def parse_txt_bytes(file_bytes):
    for enc in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
        try:
            return file_bytes.decode(enc)
        except Exception:
            continue
    return ""


def parse_uploaded_images(uploaded_files):
    valid_images, image_names, skipped_small, skipped_invalid = [], [], [], []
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
# 3. Trich xuat dac trung & suy luan truc tiep 6 thuat toan hoc may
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
        std_vec = embs.std(axis=0)  # ddof=0 theo DATA_CONTRACT
        pooled = np.concatenate([mean_vec, std_vec]).reshape(1, -1).astype(np.float32)
        X_img_pca = preprocessors["image_pca"].transform(pooled).astype(np.float32)
        X_image = np.hstack([X_img_pca, np.array([[1.0]], dtype=np.float32)]).astype(np.float32)
    else:
        X_image = np.zeros((1, config.PCA_COMPONENTS + 1), dtype=np.float32)

    X_raw = np.hstack([X_text, X_image]).astype(np.float32)
    X_scaled = preprocessors["final_scaler"].transform(X_raw).astype(np.float32)
    return X_scaled, raw_stats, has_image, clean_text


def build_image_only_scaled_matrix(embs, preprocessors):
    n = len(embs)
    pca = preprocessors["image_pca"]
    scaler = preprocessors["final_scaler"]
    mean_std = np.tile(pca.mean_[1280:].astype(np.float32), (n, 1))
    pooled = np.hstack([embs, mean_std]).astype(np.float32)
    X_img_pca = pca.transform(pooled).astype(np.float32)
    X_img = np.hstack([X_img_pca, np.ones((n, 1), dtype=np.float32)])
    X_raw = np.hstack([np.zeros((n, 72), dtype=np.float32), X_img])
    X_scaled = scaler.transform(X_raw).astype(np.float32)
    X_scaled[:, :72] = 0.0
    return X_scaled


def score_individual_images(embs, preprocessors, best_models):
    if embs is None or len(embs) == 0:
        return []
    X_sc = build_image_only_scaled_matrix(embs, preprocessors)
    pct_arr = np.clip(best_models["task1"].predict(X_sc)[:, 1], 0.0, 100.0)
    return [{"pct_ai": float(pct_arr[i]), "is_ai": bool(pct_arr[i] >= 50.0)} for i in range(len(embs))]


def run_inference(X_scaled, has_image, best_models):
    raw_pred1 = best_models["task1"].predict(X_scaled)[0]
    clipped1 = np.clip(raw_pred1, 0.0, 100.0)
    pct_ai_text = float(clipped1[0])

    if has_image == 1:
        pct_ai_image = float(clipped1[1])
        pct_ai_overall = config.TEXT_WEIGHT * pct_ai_text + config.IMAGE_WEIGHT * pct_ai_image
    else:
        pct_ai_image = None
        pct_ai_overall = pct_ai_text

    pred2 = best_models["task2"].predict(X_scaled)[0].astype(int)
    img_lbl_idx = config.TASK2_LABELS.index("Co_anh_AI")
    if has_image == 0:
        pred2[img_lbl_idx] = 0
    task2_flags = dict(zip(config.TASK2_LABELS, pred2.tolist()))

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


def extract_dt_path(dt_model, X_scaled):
    """Trich xuat duong di that tu nut goc den nut la tren Decision Tree."""
    tree = dt_model.tree_
    node_ids = dt_model.decision_path(X_scaled).indices
    x_row = X_scaled[0]
    steps = []
    for pos, nid in enumerate(node_ids):
        counts = tree.value[nid][0]
        total = float(counts.sum())
        probs = (counts / max(total, 1.0)).tolist()
        is_leaf = tree.children_left[nid] == tree.children_right[nid]
        if is_leaf:
            pred_cls = int(np.argmax(counts))
            steps.append({
                "node_id": int(nid),
                "is_leaf": True,
                "pred_cls": pred_cls,
                "probs": probs,
                "n_samples": int(tree.n_node_samples[nid]),
            })
        else:
            f_idx = int(tree.feature[nid])
            thr = float(tree.threshold[nid])
            val = float(x_row[f_idx])
            went_left = (pos + 1 < len(node_ids)) and (node_ids[pos + 1] == tree.children_left[nid])
            steps.append({
                "node_id": int(nid),
                "is_leaf": False,
                "feature_idx": f_idx,
                "feature_name": FEATURE_NAMES_137[f_idx],
                "value": val,
                "threshold": thr,
                "op": "<=" if went_left else ">",
                "n_samples": int(tree.n_node_samples[nid]),
            })
    proba = dt_model.predict_proba(X_scaled)[0].tolist()
    pred_cls = int(np.argmax(proba))
    return {"steps": steps, "pred_cls": pred_cls, "proba": [float(p) for p in proba]}


def extract_rf_detail(extra_models, X_scaled, has_image, image_only=False, X_img_batch=None):
    """Trich xuat phieu bau tung cay va Top 5 Feature Importance cua Random Forest."""
    rf3 = extra_models["rf_task3"]
    votes_raw = np.array([int(est.predict(X_scaled)[0]) for est in rf3.estimators_])
    vote_counts = np.bincount(votes_raw, minlength=3).astype(int).tolist()
    n_trees = len(rf3.estimators_)
    proba3 = rf3.predict_proba(X_scaled)[0].tolist()
    pred_cls = int(np.argmax(proba3))

    fi = rf3.feature_importances_
    top5_idx = np.argsort(fi)[::-1][:5]
    top5_fi = [(FEATURE_NAMES_137[i], float(fi[i])) for i in top5_idx]

    if image_only and X_img_batch is not None:
        pct_img = float(np.mean(np.clip(extra_models["rf_task1"].predict(X_img_batch)[:, 1], 0.0, 100.0)))
        pct_txt, pct_all = None, pct_img
    else:
        raw1 = np.clip(extra_models["rf_task1"].predict(X_scaled)[0], 0.0, 100.0)
        pct_txt = float(raw1[0])
        pct_img = float(raw1[1]) if has_image == 1 else None
        pct_all = (config.TEXT_WEIGHT * pct_txt + config.IMAGE_WEIGHT * pct_img) if has_image == 1 else pct_txt

    return {
        "n_trees": n_trees,
        "vote_counts": vote_counts,
        "pred_cls": pred_cls,
        "proba": [float(p) for p in proba3],
        "top5_fi": top5_fi,
        "pct_ai_text": pct_txt,
        "pct_ai_image": pct_img,
        "pct_ai_overall": pct_all,
    }


def extract_ridge_detail(ridge_model, X_scaled, image_only=False):
    """Tinh y_hat = w^T x + b va muc dong gop tung dac trung cua Ridge Regression."""
    target_idx = 1 if image_only else 0
    w = ridge_model.coef_[target_idx]
    b = float(ridge_model.intercept_[target_idx])
    contribs = w * X_scaled[0]
    wx_sum = float(contribs.sum())
    raw_y = b + wx_sum
    clipped_y = float(np.clip(raw_y, 0.0, 100.0))

    pos_idx = np.argsort(contribs)[::-1][:5]
    neg_idx = np.argsort(contribs)[:5]
    top_pos = [(FEATURE_NAMES_137[i], float(contribs[i])) for i in pos_idx if contribs[i] > 0.05]
    top_neg = [(FEATURE_NAMES_137[i], float(contribs[i])) for i in neg_idx if contribs[i] < -0.05]

    return {
        "target_name": "% AI Hình ảnh" if image_only else "% AI Văn bản",
        "intercept": b,
        "wx_sum": wx_sum,
        "raw_y": raw_y,
        "clipped_y": clipped_y,
        "top_pos": top_pos,
        "top_neg": top_neg,
    }


def extract_svm_detail(svm3_model, svm2_model, X_scaled, has_image):
    """Trich xuat gia tri ham quyet dinh f(x) va khoang cach hinh hoc toi sieu phang SVM."""
    scores = svm3_model.decision_function(X_scaled)[0].astype(float)
    pred_cls = int(np.argmax(scores))
    w_norm = float(np.linalg.norm(svm3_model.coef_[pred_cls]))
    signed_dist = float(scores[pred_cls] / max(w_norm, 1e-8))

    pred2 = svm2_model.predict(X_scaled)[0].astype(int)
    if has_image == 0:
        pred2[config.TASK2_LABELS.index("Co_anh_AI")] = 0
    flags = dict(zip(config.TASK2_LABELS, pred2.tolist()))

    return {
        "scores": [float(s) for s in scores],
        "pred_cls": pred_cls,
        "signed_dist": signed_dist,
        "w_norm": w_norm,
        "flags": flags,
    }


def extract_kmeans_detail(kmeans_pipe, X_scaled):
    z3 = kmeans_pipe.named_steps["pca"].transform(X_scaled)[0]
    centers = kmeans_pipe.named_steps["kmeans"].cluster_centers_
    dists = [float(np.linalg.norm(z3 - c)) for c in centers]
    cid = int(np.argmin(dists))
    return {"z3": z3, "centers": centers, "dists": dists, "cluster_id": cid}


def extract_dbscan_detail(dbscan_detector, X_scaled, ref_data):
    pca = dbscan_detector["pca"]
    z3_new = pca.transform(X_scaled)[0]
    z3_train = pca.transform(ref_data["X_train"])

    eps = float(dbscan_detector["eps"])
    min_pts = int(dbscan_detector["min_samples"])

    # Dem so diem lan can thuc te trong ban kinh eps tren tap huan luyen
    dists_all = np.linalg.norm(z3_train - z3_new, axis=1)
    n_neighbors_eps = int((dists_all <= eps).sum())

    # Kiem tra trang thai bang khoang cach toi diem loi DBSCAN (khop 03_4_dbscan.ipynb)
    core_dists, core_idxs = dbscan_detector["nn"].kneighbors(z3_new.reshape(1, -1))
    nearest_core_dist = float(core_dists[0, 0])
    is_outlier = nearest_core_dist > eps
    label = -1 if is_outlier else int(dbscan_detector["core_labels"][core_idxs[0, 0]])

    return {
        "z3_new": z3_new,
        "z3_train": z3_train,
        "dists_all": dists_all,
        "eps": eps,
        "min_pts": min_pts,
        "n_neighbors_eps": n_neighbors_eps,
        "nearest_core_dist": nearest_core_dist,
        "is_outlier": is_outlier,
        "label": label,
    }


def run_full_analysis(
    raw_text, valid_images, image_names, skipped_small, source_name,
    preprocessors, best_models, extra_models, backbone, img_preprocess, ref_data
):
    t0 = time.perf_counter()
    has_text = bool(raw_text.strip())
    has_img = len(valid_images) > 0
    embs = extract_image_embeddings(valid_images, backbone, img_preprocess) if has_img else None
    per_img_scores = score_individual_images(embs, preprocessors, best_models) if has_img else []

    if has_text:
        X_scaled, raw_stats, has_image, clean_text = extract_multimodal_features(
            raw_text, valid_images, preprocessors, backbone, img_preprocess, embs=embs
        )
        primary = run_inference(X_scaled, has_image, best_models)
        image_only = False
        X_img_batch = None
        mean_sl = float(raw_stats[TEXT_STAT_NAMES.index("avg_sent_len")])
        sentences_info, n_low, n_mix, n_ai = analyze_sentences_structured(raw_text, mean_sl)
    else:
        X_img_batch = build_image_only_scaled_matrix(embs, preprocessors)
        X_scaled = X_img_batch.mean(axis=0, keepdims=True).astype(np.float32)
        raw_stats = np.zeros(len(TEXT_STAT_NAMES), dtype=np.float32)
        has_image = 1
        clean_text = ""
        image_only = True
        img_pct = float(np.mean([s["pct_ai"] for s in per_img_scores]))
        img_lvl = 0 if img_pct < 35.0 else (1 if img_pct <= 60.0 else 2)
        co_anh_ai = int(any(s["pct_ai"] >= 50.0 for s in per_img_scores) or img_pct >= 50.0)
        primary = {
            "pct_ai_text": None,
            "pct_ai_image": img_pct,
            "pct_ai_overall": img_pct,
            "task2_flags": {
                "Co_van_ban_AI": 0,
                "Co_anh_AI": co_anh_ai,
                "Tu_lam_goc": 0 if co_anh_ai else 1,
                "Tron_lan_nguoi_AI": 0,
            },
            "alert_level": img_lvl,
            "cluster_id": int(best_models["task4"].predict(X_scaled)[0]),
        }
        sentences_info, n_low, n_mix, n_ai = [], 0, 0, 0

    # Chay day du 6 thuat toan tren chinh mau nay de dong bo sang Tab 2
    dt_detail = extract_dt_path(extra_models["dt_task3"], X_scaled)
    rf_detail = extract_rf_detail(extra_models, X_scaled, has_image, image_only=image_only, X_img_batch=X_img_batch)
    ridge_detail = extract_ridge_detail(best_models["task1"], X_scaled, image_only=image_only)
    svm_detail = extract_svm_detail(best_models["task3"], best_models["task2"], X_scaled, has_image)
    km_detail = extract_kmeans_detail(best_models["task4"], X_scaled)
    db_detail = extract_dbscan_detail(extra_models["dbscan"], X_scaled, ref_data)

    return {
        "source_name": source_name,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "has_text": has_text,
        "image_only": image_only,
        "has_image": has_image,
        "valid_images": valid_images,
        "image_names": image_names,
        "skipped_small": skipped_small,
        "per_img_scores": per_img_scores,
        "X_scaled": X_scaled,
        "raw_stats": raw_stats,
        "primary": primary,
        "sentences_info": sentences_info,
        "sent_counts": (n_low, n_mix, n_ai),
        "six": {
            "dt": dt_detail,
            "rf": rf_detail,
            "ridge": ridge_detail,
            "svm": svm_detail,
            "kmeans": km_detail,
            "dbscan": db_detail,
        },
        "elapsed_s": time.perf_counter() - t0,
    }


def analyze_sentences_structured(raw_text, mean_sent_len):
    paragraphs = [p.strip() for p in raw_text.splitlines() if p.strip()]
    para_items = []
    n_low, n_mix, n_ai = 0, 0, 0
    for para in paragraphs:
        sent_list = []
        for s in split_sentences_vi(para):
            score, reasons = score_sentence_suspicion(s, mean_sent_len)
            pct_tag = int(round(min(98.0, max(5.0, score * 100.0)) / 5.0) * 5)
            if score >= 0.60:
                cat = "ai"
                n_ai += 1
            elif score >= 0.35:
                cat = "mix"
                n_mix += 1
            else:
                cat = "human"
                n_low += 1
            sent_list.append({"text": s, "score": score, "pct": pct_tag, "cat": cat, "reasons": reasons})
        para_items.append(sent_list)
    return para_items, n_low, n_mix, n_ai


def render_document_html(para_items, show_highlight=True):
    if not para_items:
        return "<div class='doc-canvas' style='color:#64748B;'>Không có văn bản để hiển thị.</div>"
    p_html = []
    for sents in para_items:
        parts = []
        for item in sents:
            safe = html.escape(item["text"])
            if not show_highlight or item["cat"] == "human":
                parts.append(safe)
            elif item["cat"] == "ai":
                tip = html.escape("; ".join(item["reasons"]))
                parts.append(
                    f"<span class='hl-ai' title='{tip}'>{safe}"
                    f"<span class='hl-tag hl-tag-ai'>[{item['pct']}% AI]</span></span>"
                )
            else:
                tip = html.escape("; ".join(item["reasons"]))
                parts.append(
                    f"<span class='hl-mix' title='{tip}'>{safe}"
                    f"<span class='hl-tag hl-tag-mix'>[{item['pct']}% AI]</span></span>"
                )
        p_html.append("<p>" + " ".join(parts) + "</p>")
    return "<div class='doc-canvas'>" + "".join(p_html) + "</div>"


# Giu cac ham tuong thich bo kiem thu tu dong
def build_highlighted_html(raw_text, mean_sent_len):
    para_items, n_low, n_mix, n_ai = analyze_sentences_structured(raw_text, mean_sent_len)
    return render_document_html(para_items, True), n_low + n_mix + n_ai, n_mix, n_ai


def build_suspicion_reasons(clean_text, raw_stats, result, has_image, n_images, skipped_small, n_mid, n_high):
    stat_map = dict(zip(TEXT_STAT_NAMES, raw_stats.tolist()))
    return [
        f"Mật độ cụm từ nối: {stat_map['ai_connector_density']:.3f}.",
        f"Độ biến thiên độ dài câu (Burstiness): {stat_map['burstiness']:.1f}, CV: {stat_map['cv_sentence_len']:.2f}.",
        f"Câu đánh dấu nghi vấn: {n_high} cao, {n_mid} trộn lẫn.",
    ]


def generate_oral_questions(result, has_image):
    return [
        "Giải thích luận điểm chính bằng lời của bạn ở các đoạn được đánh dấu.",
        "Trình bày nguồn gốc các hình minh họa sử dụng trong tài liệu.",
    ]


# ==============================================================================
# 4. Cac ham ve bieu do truc quan cho Tab 2 (6 thuat toan tren mau moi)
# ==============================================================================
def style_ax(ax):
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=8.8)
    ax.grid(alpha=0.22, color="#CBD5E1", linestyle="--")


def plot_decision_tree_path(dt_detail):
    steps = dt_detail["steps"]
    n_steps = len(steps)
    fig_h = max(4.2, n_steps * 0.88)
    fig, ax = plt.subplots(figsize=(9.2, fig_h), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, n_steps + 0.35)
    ax.axis("off")

    cls_names = ["Thấp (Người viết)", "Trung bình (Trộn lẫn)", "Cao (Nghi vấn AI)"]
    cls_colors = ["#10B981", "#F59E0B", "#F97316"]
    cls_bg = ["#ECFDF5", "#FFFBEB", "#FFF7ED"]

    for i, stp in enumerate(steps):
        y = n_steps - 1 - i
        if stp["is_leaf"]:
            c = stp["pred_cls"]
            box = mpatches.FancyBboxPatch(
                (1.6, y - 0.34), 6.8, 0.68,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=cls_bg[c], edgecolor=cls_colors[c], linewidth=2.0,
            )
            ax.add_patch(box)
            p_txt = f"Thấp {stp['probs'][0]*100:.0f}%  |  TB {stp['probs'][1]*100:.0f}%  |  Cao {stp['probs'][2]*100:.0f}%"
            ax.text(
                5.0, y + 0.08,
                f"Nút lá #{stp['node_id']}  ->  Dự đoán: {cls_names[c]}",
                ha="center", va="center", fontsize=10, fontweight="bold", color="#0F172A",
            )
            ax.text(
                5.0, y - 0.16,
                f"Xác suất: {p_txt}  (n = {stp['n_samples']} mẫu train)",
                ha="center", va="center", fontsize=8.3, color="#475569",
            )
        else:
            edge_c = "#0F172A" if i == 0 else "#3B82F6"
            bg_c = "#F8FAFC" if i == 0 else "#EFF6FF"
            box = mpatches.FancyBboxPatch(
                (1.4, y - 0.32), 7.2, 0.64,
                boxstyle="round,pad=0.05,rounding_size=0.12",
                facecolor=bg_c, edgecolor=edge_c, linewidth=1.4,
            )
            ax.add_patch(box)
            prefix = "Nút gốc" if i == 0 else f"Bước {i + 1}"
            ax.text(
                5.0, y + 0.09,
                f"{prefix} (#{stp['node_id']}):  IF  {stp['feature_name']}  {stp['op']}  {stp['threshold']:.3f}",
                ha="center", va="center", fontsize=9.3, fontweight="bold", color="#0F172A",
            )
            ax.text(
                5.0, y - 0.14,
                f"Giá trị chuẩn hóa của mẫu mới = {stp['value']:.3f}  (thỏa nhánh {stp['op']})",
                ha="center", va="center", fontsize=8.2, color="#475569",
            )
            # Mui ten xuong nut ke tiep
            ax.annotate(
                "", xy=(5.0, y - 0.64), xytext=(5.0, y - 0.35),
                arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.6),
            )

    ax.set_title("Đường đi suy luận thực tế từ nút gốc đến nút lá (Decision Tree)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=8)
    fig.tight_layout()
    return fig


def plot_random_forest_votes(rf_detail):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    # Bieu do 1: Phieu bau cua 200 cay
    labels = ["Thấp\n(Người)", "Trung bình\n(Trộn lẫn)", "Cao\n(AI)"]
    counts = rf_detail["vote_counts"]
    colors = ["#10B981", "#F59E0B", "#F97316"]
    bars = ax1.bar(labels, counts, color=colors, width=0.52, edgecolor="none")
    style_ax(ax1)
    ax1.set_ylim(0, max(counts) * 1.24 + 8)
    ax1.set_ylabel("Số cây bầu chọn", fontsize=9, color="#334155")
    ax1.set_title(f"Phân bổ phiếu bầu trên mẫu mới ({rf_detail['n_trees']} cây)", fontsize=10, fontweight="bold", color="#0F172A")
    for b, cnt in zip(bars, counts):
        pct = cnt / max(rf_detail["n_trees"], 1) * 100.0
        ax1.text(
            b.get_x() + b.get_width() / 2.0, cnt + max(counts) * 0.03 + 1.5,
            f"{cnt}/{rf_detail['n_trees']}\n({pct:.0f}%)",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A",
        )

    # Bieu do 2: Top 5 Feature Importance
    fi_items = rf_detail["top5_fi"][::-1]
    f_names = [x[0] for x in fi_items]
    f_vals = [x[1] * 100.0 for x in fi_items]
    bars2 = ax2.barh(f_names, f_vals, color="#0F172A", alpha=0.84, height=0.52)
    style_ax(ax2)
    ax2.set_xlim(0, max(f_vals) * 1.28 + 0.5)
    ax2.set_xlabel("Độ quan trọng (%)", fontsize=9, color="#334155")
    ax2.set_title("Top 5 đặc trưng quan trọng nhất (Random Forest)", fontsize=10, fontweight="bold", color="#0F172A")
    for b, v in zip(bars2, f_vals):
        ax2.text(
            v + max(f_vals) * 0.03, b.get_y() + b.get_height() / 2.0,
            f"{v:.2f}%", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#0F172A",
        )

    fig.tight_layout(pad=1.6)
    return fig


def plot_ridge_contributions(ridge_detail):
    items = ridge_detail["top_neg"][::-1] + ridge_detail["top_pos"]
    if not items:
        items = [("Hệ số chặn b", ridge_detail["intercept"])]

    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = ["#F97316" if v > 0 else "#10B981" for v in vals]

    fig, ax = plt.subplots(figsize=(9.8, max(3.6, len(items) * 0.42 + 0.9)), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    bars = ax.barh(names, vals, color=colors, height=0.58)
    style_ax(ax)
    ax.axvline(0.0, color="#0F172A", linewidth=1.1)

    max_abs = max(abs(v) for v in vals) if vals else 1.0
    ax.set_xlim(-max_abs * 1.3, max_abs * 1.3)
    ax.set_xlabel("Đóng góp tuyến tính w_j * x_j vào điểm % AI", fontsize=9, color="#334155")
    ax.set_title(
        f"Top đặc trưng đẩy tăng / giảm {ridge_detail['target_name']}  "
        f"(b = {ridge_detail['intercept']:.1f}  ->  y_hat = {ridge_detail['clipped_y']:.1f}%)",
        fontsize=10, fontweight="bold", color="#0F172A",
    )
    for bar, v in zip(bars, vals):
        offset = max_abs * 0.035
        ha = "left" if v >= 0 else "right"
        x_pos = v + offset if v >= 0 else v - offset
        ax.text(
            x_pos, bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.2f}", va="center", ha=ha, fontsize=8.3, fontweight="bold", color="#0F172A",
        )
    fig.tight_layout()
    return fig


def plot_svm_margin_2d(svm3_model, svm_detail, X_scaled, ref_data):
    """Chieu du lieu len mat phang 2D chinh xac theo phap tuyen sieu phang SVM chien thang."""
    X_tr = ref_data["X_train"]
    y_tr = ref_data["y_task3"]
    c_win = svm_detail["pred_cls"]

    w1 = svm3_model.coef_[c_win].astype(np.float64)
    w1_norm = max(float(np.linalg.norm(w1)), 1e-8)
    u1 = w1 / w1_norm
    b1 = float(svm3_model.intercept_[c_win])

    # Truc thu 2 truc giao voi u1 (tu phap tuyen lop thu 2)
    other_scores = [(svm_detail["scores"][i], i) for i in range(3) if i != c_win]
    c_sec = max(other_scores)[1]
    w2 = svm3_model.coef_[c_sec].astype(np.float64)
    u2 = w2 - np.dot(w2, u1) * u1
    u2_norm = max(float(np.linalg.norm(u2)), 1e-8)
    u2 = u2 / u2_norm

    # Toa do ngang = khoang cach hinh hoc co dau f(x) / ||w|| toi sieu phang chien thang
    x_tr_1 = (X_tr @ u1) + (b1 / w1_norm)
    x_tr_2 = X_tr @ u2
    x_new_1 = float((X_scaled[0] @ u1) + (b1 / w1_norm))
    x_new_2 = float(X_scaled[0] @ u2)
    margin_w = 1.0 / w1_norm

    fig, ax = plt.subplots(figsize=(9.8, 4.3), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax)

    cls_names = ["Thấp (Người)", "Trung bình (Trộn lẫn)", "Cao (AI)"]
    cls_colors = ["#10B981", "#F59E0B", "#EF4444"]
    for cid in range(3):
        m = y_tr == cid
        ax.scatter(
            x_tr_1[m], x_tr_2[m], s=20, alpha=0.38, color=cls_colors[cid],
            label=cls_names[cid], edgecolors="none",
        )

    # Vung le SVM f(x) in [-1, +1] va ranh gioi f(x) = 0
    ax.axvspan(-margin_w, margin_w, color="#E2E8F0", alpha=0.38, label="Vùng lề (-1 ≤ f(x) ≤ +1)")
    ax.axvline(0.0, color="#0F172A", linewidth=2.0, label=f"Ranh giới f_{cls_names[c_win].split()[0]}(x) = 0")
    ax.axvline(margin_w, color="#64748B", linewidth=1.2, linestyle="--")
    ax.axvline(-margin_w, color="#64748B", linewidth=1.2, linestyle="--")

    # Mau moi + mui ten khoang cach den sieu phang
    ax.scatter(
        [x_new_1], [x_new_2], s=260, marker="*", color="#0F172A",
        edgecolors="#FFFFFF", linewidths=1.2, zorder=6, label="Mẫu mới từ Tab 1",
    )
    ax.annotate(
        f"Mẫu mới\nf(x)={svm_detail['scores'][c_win]:+.2f}",
        xy=(x_new_1, x_new_2), xytext=(x_new_1 + margin_w * 0.45, x_new_2 + 0.6),
        fontsize=8.5, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#0F172A", lw=1),
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2),
    )

    ax.set_xlabel(f"Khoảng cách hình học có dấu tới siêu phẳng lớp '{cls_names[c_win]}' (d = f(x) / ||w||)", fontsize=8.8, color="#334155")
    ax.set_ylabel("Trục phân tách trực giao phụ", fontsize=8.8, color="#334155")
    ax.set_title("Biểu đồ siêu phẳng và vùng lề SVM (LinearSVC) trên mẫu mới", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", ncol=2)
    fig.tight_layout()
    return fig


def plot_kmeans_scatter(kmeans_pipe, km_detail, ref_data):
    pca = kmeans_pipe.named_steps["pca"]
    km = kmeans_pipe.named_steps["kmeans"]
    z3_tr = pca.transform(ref_data["X_train"])
    lbl_tr = km.predict(z3_tr)
    centers = km_detail["centers"]
    z_new = km_detail["z3"]
    c_win = km_detail["cluster_id"]

    fig, ax = plt.subplots(figsize=(9.8, 4.35), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax)

    c_colors = {0: "#F97316", 1: "#10B981", 2: "#F59E0B"}
    for cid in range(3):
        m = lbl_tr == cid
        ax.scatter(
            z3_tr[m, 0], z3_tr[m, 1], s=18, alpha=0.34, color=c_colors[cid],
            label=CLUSTER_NAMES[cid], edgecolors="none",
        )
        # Tam cum
        ax.scatter(
            [centers[cid, 0]], [centers[cid, 1]], s=150, marker="D",
            color=c_colors[cid], edgecolors="#0F172A", linewidths=1.4, zorder=5,
        )
        ax.text(
            centers[cid, 0] + 0.14, centers[cid, 1] + 0.14, f"C{cid + 1}",
            fontsize=9.5, fontweight="bold", color="#0F172A", zorder=6,
        )
        # Duong noi khoang cach tu mau moi den tung tam cum
        is_best = cid == c_win
        ax.plot(
            [z_new[0], centers[cid, 0]], [z_new[1], centers[cid, 1]],
            linestyle="-" if is_best else "--",
            linewidth=2.0 if is_best else 1.1,
            color="#0F172A" if is_best else "#94A3B8",
            zorder=4,
        )
        mid_x = (z_new[0] + centers[cid, 0]) / 2.0
        mid_y = (z_new[1] + centers[cid, 1]) / 2.0
        ax.text(
            mid_x, mid_y, f"d={km_detail['dists'][cid]:.2f}",
            fontsize=8, fontweight="bold" if is_best else "normal",
            color="#0F172A" if is_best else "#64748B",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
        )

    ax.scatter(
        [z_new[0]], [z_new[1]], s=290, marker="*", color="#0F172A",
        edgecolors="#FFFFFF", linewidths=1.3, zorder=7, label="Mẫu mới từ Tab 1",
    )
    ax.set_xlabel("Thành phần chính PC1 (PCA 3D)", fontsize=8.8, color="#334155")
    ax.set_ylabel("Thành phần chính PC2 (PCA 3D)", fontsize=8.8, color="#334155")
    ax.set_title("Vị trí mẫu mới và khoảng cách tới 3 tâm cụm K-Means++", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    fig.tight_layout()
    return fig


def plot_dbscan_scatter(db_detail):
    z_tr = db_detail["z3_train"]
    z_new = db_detail["z3_new"]
    dists = db_detail["dists_all"]
    eps = db_detail["eps"]

    in_eps = dists <= eps
    out_eps = ~in_eps

    fig, ax = plt.subplots(figsize=(9.8, 4.4), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    style_ax(ax)

    ax.scatter(
        z_tr[out_eps, 0], z_tr[out_eps, 1], s=18, alpha=0.30, color="#94A3B8",
        label="Điểm huấn luyện ngoài bán kính ε", edgecolors="none",
    )
    if in_eps.any():
        ax.scatter(
            z_tr[in_eps, 0], z_tr[in_eps, 1], s=34, alpha=0.85, color="#10B981",
            label=f"Điểm lân cận trong ε (n = {db_detail['n_neighbors_eps']})",
            edgecolors="#FFFFFF", linewidths=0.4, zorder=4,
        )

    circle_c = "#EF4444" if db_detail["is_outlier"] else "#10B981"
    circ = mpatches.Circle(
        (z_new[0], z_new[1]), radius=eps,
        facecolor=circle_c, alpha=0.10, edgecolor=circle_c,
        linestyle="--", linewidth=1.8, zorder=3,
        label=f"Vùng bán kính ε = {eps:.1f}",
    )
    ax.add_patch(circ)
    ax.scatter(
        [z_new[0]], [z_new[1]], s=290, marker="*", color=circle_c,
        edgecolors="#0F172A", linewidths=1.1, zorder=6, label="Mẫu mới từ Tab 1",
    )

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Thành phần chính PC1 (PCA 3D)", fontsize=8.8, color="#334155")
    ax.set_ylabel("Thành phần chính PC2 (PCA 3D)", fontsize=8.8, color="#334155")
    status_txt = "Ngoại lai (-1)" if db_detail["is_outlier"] else f"Bình thường (Cụm {db_detail['label']})"
    ax.set_title(
        f"Kiểm tra vùng mật độ DBSCAN quanh mẫu mới  —  {status_txt}",
        fontsize=10.2, fontweight="bold", color="#0F172A",
    )
    ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    fig.tight_layout()
    return fig


# ==============================================================================
# 5. Cac ham render giao dien Tab 1 (Nguoi dung that) va Tab 2 (Thuyet trinh 6 thuat toan)
# ==============================================================================
def score_accent_color(pct, is_image_only=False):
    low_thr = 35.0 if is_image_only else 20.0
    if pct < low_thr:
        return "#10B981"
    if pct <= 60.0:
        return "#F59E0B"
    return "#F97316"


def derive_submission_style(prim, six):
    """Dong bo nhan Phong cach bai nop giua Tab 1 va Buoc 5 cua Tab 2."""
    if six["dbscan"]["is_outlier"]:
        return (
            "Bất thường",
            "tag-red",
            "Cách diễn đạt và cấu trúc khác biệt rõ rệt so với nhóm bài chuẩn.",
        )
    if prim["cluster_id"] == 1:
        return ("Tự làm", "tag-green", "Nhịp điệu câu linh hoạt, tự nhiên.")
    return (
        "Hỗn hợp",
        "tag-amber",
        "Có đan xen cấu trúc câu đều và từ nối khuôn mẫu.",
    )


def render_end_to_end_pipeline(analysis):
    """So do luong 5 buoc tong hop tren chinh mau moi trong st.session_state."""
    prim = analysis["primary"]
    six = analysis["six"]
    stats = dict(zip(TEXT_STAT_NAMES, analysis["raw_stats"].tolist()))
    dt_d, rf_d, rg_d, sv_d = six["dt"], six["rf"], six["ridge"], six["svm"]
    km_d, db_d = six["kmeans"], six["dbscan"]

    cls_names = ["Thấp", "Trung bình", "Cao"]
    n_words = len(analysis["clean_text"].split()) if analysis["has_text"] else 0
    n_sents = sum(analysis["sent_counts"])
    n_imgs = len(analysis["valid_images"])

    burst_s = "N/A" if not analysis["has_text"] else f"{stats['burstiness']:.2f}"
    conn_s = "N/A" if not analysis["has_text"] else f"{stats['ai_connector_density']:.3f}"
    ttr_s = "N/A" if not analysis["has_text"] else f"{stats['ttr']:.2f}"
    sl_s = "N/A" if not analysis["has_text"] else f"{stats['avg_sent_len']:.1f} từ"
    img_sc_s = "N/A" if prim["pct_ai_image"] is None else f"{prim['pct_ai_image']:.1f}%"

    # Ket qua tung mo hinh cho Buoc 3 & Buoc 4
    dt_out = f"<strong>{cls_names[dt_d['pred_cls']]}</strong> (nhánh {len(dt_d['steps']) - 1} bước, {max(dt_d['proba']) * 100:.0f}%)"
    rf_votes = rf_d["vote_counts"][rf_d["pred_cls"]]
    rf_out = f"<strong>{cls_names[rf_d['pred_cls']]}</strong> · <strong>{rf_d['pct_ai_overall']:.1f}% AI</strong> ({rf_votes}/{rf_d['n_trees']} cây)"
    rg_out = f"<strong>{rg_d['clipped_y']:.1f}% AI</strong> (w^T x + b = {rg_d['raw_y']:.2f})"
    sv_score = sv_d["scores"][sv_d["pred_cls"]]
    sv_sign = "dương +" if sv_score >= 0 else "âm "
    sv_out = f"<strong>{cls_names[sv_d['pred_cls']]}</strong> (f(x) = {sv_score:+.3f}, dấu {sv_sign.strip()})"

    km_cid = km_d["cluster_id"]
    km_out = f"<strong>{CLUSTER_NAMES[km_cid]}</strong> (d min = {km_d['dists'][km_cid]:.2f})"
    db_badge = (
        "<span style='color:#EF4444;font-weight:700;'>Ngoại lai (-1)</span>"
        if db_d["is_outlier"]
        else f"<span style='color:#10B981;font-weight:700;'>Bình thường (Cụm {db_d['label']})</span>"
    )
    db_out = f"{db_badge} ({db_d['n_neighbors_eps']} lân cận / MinPts = {db_d['min_pts']})"

    # Buoc 5: Khop 100% voi Tab 1
    overall = prim["pct_ai_overall"]
    lvl_txt, _, lvl_cls = ALERT_META[prim["alert_level"]]
    style_lbl, style_cls, _ = derive_submission_style(prim, six)
    txt_str = "N/A" if prim["pct_ai_text"] is None else f"{prim['pct_ai_text']:.0f}%"
    img_str = "N/A" if prim["pct_ai_image"] is None else f"{prim['pct_ai_image']:.0f}%"

    st.markdown(
        "<div class='section-label' style='margin-top:0;margin-bottom:0.6rem;'>"
        "Quy trình xử lý tổng hợp (End-to-End Pipeline)"
        "</div>"
        "<div class='e2e-wrap'>"
        # Hang 1: Buoc 1 -> Buoc 2
        "<div class='e2e-row'>"
        "<div class='e2e-card' style='flex:0.88;'>"
        "<div class='e2e-step-hdr'><span class='e2e-num'>BƯỚC 1</span><span class='e2e-title'>Đầu vào (từ Tab 1)</span></div>"
        f"<div class='e2e-meta-line'><strong>Nguồn:</strong> {html.escape(analysis['source_name'])}</div>"
        "<div class='e2e-pill-row' style='margin-top:0.42rem;margin-bottom:0;'>"
        f"<span class='e2e-pill'>Số từ: <strong>{n_words}</strong></span>"
        f"<span class='e2e-pill'>Số câu: <strong>{n_sents}</strong></span>"
        f"<span class='e2e-pill'>Số ảnh: <strong>{n_imgs}</strong></span>"
        "</div></div>"
        "<div class='e2e-harrow'>&rarr;</div>"
        "<div class='e2e-card' style='flex:1.52;'>"
        "<div class='e2e-step-hdr'><span class='e2e-num'>BƯỚC 2</span><span class='e2e-title'>Tiền xử lý &amp; Trích xuất đặc trưng (Vector x)</span></div>"
        "<div class='e2e-pill-row'>"
        f"<span class='e2e-pill'>Burstiness: <strong>{burst_s}</strong></span>"
        f"<span class='e2e-pill'>Mật độ từ nối: <strong>{conn_s}</strong></span>"
        f"<span class='e2e-pill'>TTR: <strong>{ttr_s}</strong></span>"
        f"<span class='e2e-pill'>Độ dài câu TB: <strong>{sl_s}</strong></span>"
        f"<span class='e2e-pill'>Điểm ảnh TB: <strong>{img_sc_s}</strong></span>"
        "</div>"
        "<div class='e2e-note'>Chuẩn hóa <strong>StandardScaler</strong> (137 chiều: TF-IDF SVD + 8 chỉ số văn phong + MobileNetV2 PCA) đồng bộ cho nhóm mô hình khoảng cách &amp; siêu phẳng.</div>"
        "</div></div>"
        "<div class='e2e-varrow'>&darr;</div>"
        # Hang 2: Buoc 3 (Co giam sat) | Buoc 4 (Khong giam sat)
        "<div class='e2e-row'>"
        "<div class='e2e-card' style='flex:1.42;'>"
        "<div class='e2e-step-hdr'><span class='e2e-num'>BƯỚC 3</span><span class='e2e-title'>Nhánh Có giám sát (4 mô hình song song trên vector x)</span></div>"
        "<div class='e2e-model-list'>"
        f"<div class='e2e-model-row'><span class='e2e-model-name'>Decision Tree</span><span class='e2e-model-out'>{dt_out}</span></div>"
        f"<div class='e2e-model-row'><span class='e2e-model-name'>Random Forest</span><span class='e2e-model-out'>{rf_out}</span></div>"
        f"<div class='e2e-model-row'><span class='e2e-model-name'>Ridge Regression</span><span class='e2e-model-out'>{rg_out}</span></div>"
        f"<div class='e2e-model-row'><span class='e2e-model-name'>SVM (LinearSVC)</span><span class='e2e-model-out'>{sv_out}</span></div>"
        "</div></div>"
        "<div class='e2e-card' style='flex:1.0;'>"
        "<div class='e2e-step-hdr'><span class='e2e-num'>BƯỚC 4</span><span class='e2e-title'>Nhánh Không giám sát (Định vị mẫu so với lớp)</span></div>"
        "<div class='e2e-model-list'>"
        f"<div class='e2e-model-row'><span class='e2e-model-name'>K-Means++</span><span class='e2e-model-out'>{km_out}</span></div>"
        f"<div class='e2e-model-row'><span class='e2e-model-name'>DBSCAN</span><span class='e2e-model-out'>{db_out}</span></div>"
        "</div>"
        "<div class='e2e-note' style='margin-top:0.5rem;'>Chiếu vector x xuống không gian PCA(3) để đối chiếu tâm cụm phong cách và vùng mật độ bán kính ε = 1.0.</div>"
        "</div></div>"
        "<div class='e2e-varrow'>&darr;</div>"
        # Hang 3: Buoc 5 Tong hop dap an cuoi cung (khop voi Tab 1)
        "<div class='e2e-card'>"
        "<div class='e2e-step-hdr'><span class='e2e-num'>BƯỚC 5</span><span class='e2e-title'>Tổng hợp đáp án cuối cùng (khớp với Tab 1)</span></div>"
        "<div class='e2e-final-bar'>"
        "<div style='display:flex;align-items:center;gap:0.7rem;'>"
        f"<span class='e2e-final-score'>{overall:.0f}% nghi vấn AI</span>"
        f"<span class='lvl-badge {lvl_cls}'>Mức {lvl_txt}</span>"
        "</div>"
        f"<div style='font-size:0.83rem;color:#334155;'>Văn bản: <strong>{txt_str}</strong> &nbsp;·&nbsp; Hình ảnh: <strong>{img_str}</strong></div>"
        "<div style='display:flex;align-items:center;gap:0.45rem;font-size:0.82rem;color:#475569;'>"
        f"<span>Phong cách bài nộp:</span><span class='tag-chip {style_cls}'>{style_lbl}</span>"
        "</div>"
        "</div></div>"
        "</div>"
        "<hr class='e2e-divider'/>"
        "<div class='section-label' style='margin-top:0;margin-bottom:0.45rem;'>Phân tích chi tiết từng thuật toán</div>",
        unsafe_allow_html=True,
    )


def render_process_flow(steps):
    parts = []
    for idx, (title, desc) in enumerate(steps):
        if idx > 0:
            parts.append("<div class='flow-arrow'>&rarr;</div>")
        parts.append(
            "<div class='flow-step'>"
            f"<div class='flow-idx'>BƯỚC {idx + 1}</div>"
            f"<div class='flow-title'>{html.escape(title)}</div>"
            f"<div class='flow-desc'>{html.escape(desc)}</div>"
            "</div>"
        )
    st.markdown("<div class='flow-row'>" + "".join(parts) + "</div>", unsafe_allow_html=True)


def render_tab_user(preprocessors, best_models, extra_models, backbone, img_preprocess, ref_data):
    analysis = st.session_state.get("analysis")
    cur_source = analysis["source_name"] if analysis else "Chưa chọn nội dung"

    # Thanh tren cung Tab 1: AI-Screen | Nguon dang kiem tra | Nut Tai file moi
    tb_left, tb_btn = st.columns([82, 18], vertical_alignment="center")
    with tb_left:
        st.markdown(
            "<div class='screen-topbar' style='margin-bottom:0;'>"
            "<div class='brand-group'>"
            "<span class='brand-mark'>AS</span>"
            "<span class='brand-name'>AI-Screen</span>"
            "</div>"
            f"<span class='source-pill' title='{html.escape(cur_source)}'>{html.escape(cur_source)}</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    with tb_btn:
        if st.button("Tải file mới", width="stretch", key="btn_reset_file"):
            st.session_state["analysis"] = None
            st.session_state["input_text_area"] = ""
            st.session_state["uploader_ver"] = st.session_state.get("uploader_ver", 0) + 1
            st.rerun()

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    # Bo cuc 2 cot: 65% trai / 35% phai
    col_l, col_r = st.columns([65, 35], gap="large")

    with col_l:
        if analysis is None:
            pasted = st.text_area(
                "Dán văn bản tiếng Việt",
                key="input_text_area",
                height=250,
                label_visibility="collapsed",
                placeholder="Dán văn bản tiếng Việt vào đây để kiểm tra, hoặc tải tệp .docx, .pdf, .txt và hình ảnh ở bên dưới...",
            )

            up_ver = st.session_state.get("uploader_ver", 0)
            uploaded_files = st.file_uploader(
                "Tải tệp (.docx, .pdf, .txt) hoặc hình ảnh (.png, .jpg, .webp)",
                type=["docx", "pdf", "txt", "png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key=f"main_uploader_{up_ver}",
            )

            w_cnt = len(pasted.split()) if pasted.strip() else 0
            c_info, c_act = st.columns([68, 32], vertical_alignment="center")
            c_info.markdown(
                f"<div style='font-size:0.82rem;color:#64748B;font-variant-numeric:tabular-nums;'>"
                f"{w_cnt} từ · Hỗ trợ DOCX, PDF, TXT và hình ảnh PNG/JPG/WEBP"
                f"</div>",
                unsafe_allow_html=True,
            )
            run_clicked = c_act.button("Phân tích", type="primary", width="stretch", key="btn_analyze")

            if run_clicked:
                doc_files = [f for f in (uploaded_files or []) if f.name.lower().endswith(DOC_EXTS)]
                img_files = [f for f in (uploaded_files or []) if f.name.lower().endswith(IMAGE_EXTS)]

                raw_text = ""
                valid_images, image_names = [], []
                skipped_small = 0
                source_name = ""

                if doc_files:
                    df = doc_files[0]
                    source_name = df.name
                    fb = df.getvalue()
                    lname = df.name.lower()
                    if lname.endswith(".docx"):
                        raw_text, doc_imgs, doc_sk = parse_docx_bytes(fb)
                    elif lname.endswith(".pdf"):
                        raw_text, doc_imgs, doc_sk = parse_pdf_bytes(fb)
                    else:
                        raw_text, doc_imgs, doc_sk = parse_txt_bytes(fb), [], 0
                    valid_images = list(doc_imgs)
                    image_names = [f"Ảnh {i + 1}" for i in range(len(doc_imgs))]
                    skipped_small = doc_sk
                    if img_files:
                        ex_im, ex_nm, sm_nm, _ = parse_uploaded_images(img_files)
                        valid_images.extend(ex_im)
                        image_names.extend(ex_nm)
                        skipped_small += len(sm_nm)
                elif img_files:
                    valid_images, image_names, sm_nm, bad_nm = parse_uploaded_images(img_files)
                    skipped_small = len(sm_nm)
                    if bad_nm:
                        st.warning("Không đọc được tệp ảnh: " + ", ".join(bad_nm[:3]))
                    if pasted.strip():
                        raw_text = pasted.strip()
                        source_name = f"Văn bản + {len(valid_images)} ảnh"
                    elif valid_images:
                        source_name = image_names[0] if len(image_names) == 1 else f"{len(image_names)} hình ảnh tải lên"
                elif pasted.strip():
                    raw_text = pasted.strip()
                    source_name = "Văn bản nhập trực tiếp"

                if not raw_text.strip() and not valid_images:
                    st.warning("Vui lòng nhập văn bản hoặc tải tệp hợp lệ trước khi bấm Phân tích.")
                else:
                    with st.spinner("Đang phân tích nội dung..."):
                        st.session_state["analysis"] = run_full_analysis(
                            raw_text, valid_images, image_names, skipped_small, source_name,
                            preprocessors, best_models, extra_models, backbone, img_preprocess, ref_data,
                        )
                    st.rerun()
        else:
            # Hien thi ket qua ben trai: thanh breakdown 3 doan + cong tac highlight + van ban + anh
            if analysis["has_text"]:
                n_low, n_mix, n_ai = analysis["sent_counts"]
                n_tot = max(n_low + n_mix + n_ai, 1)
                p_low = n_low / n_tot * 100.0
                p_mix = n_mix / n_tot * 100.0
                p_ai = max(0.0, 100.0 - p_low - p_mix)

                st.markdown(
                    "<div class='bd-card'>"
                    "<div style='display:flex;justify-content:space-between;align-items:center;'>"
                    "<span style='font-size:0.8rem;font-weight:700;color:#0F172A;'>Phân bổ theo từng câu</span>"
                    f"<span style='font-size:0.76rem;color:#64748B;'>{len(analysis['clean_text'].split())} từ · {n_tot} câu</span>"
                    "</div>"
                    "<div class='bd-bar'>"
                    f"<div style='width:{p_low:.1f}%;background:#10B981;'></div>"
                    f"<div style='width:{p_mix:.1f}%;background:#F59E0B;'></div>"
                    f"<div style='width:{p_ai:.1f}%;background:#F97316;'></div>"
                    "</div>"
                    "<div class='bd-legend'>"
                    f"<span><span class='bd-dot' style='background:#10B981;'></span>Người viết: {p_low:.0f}% ({n_low})</span>"
                    f"<span><span class='bd-dot' style='background:#F59E0B;'></span>Trộn lẫn: {p_mix:.0f}% ({n_mix})</span>"
                    f"<span><span class='bd-dot' style='background:#F97316;'></span>AI: {p_ai:.0f}% ({n_ai})</span>"
                    "</div></div>",
                    unsafe_allow_html=True,
                )

                show_hl = st.toggle("Highlight câu nghi vấn", value=True, key="toggle_highlight")
                st.markdown(
                    render_document_html(analysis["sentences_info"], show_highlight=show_hl),
                    unsafe_allow_html=True,
                )

            if analysis["has_image"] == 1:
                st.markdown(
                    f"<div class='section-label' style='margin-top:1rem;'>"
                    f"Hình ảnh trong nội dung ({len(analysis['valid_images'])} ảnh)"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                with st.container(key="tab1_thumbs"):
                    shown = analysis["valid_images"][:8]
                    n_cols = 2 if len(shown) <= 2 else 3
                    cols = st.columns(n_cols)
                    for idx, im in enumerate(shown):
                        sc_info = analysis["per_img_scores"][idx]
                        lbl = "Nghi vấn AI" if sc_info["is_ai"] else "Thật"
                        tag_c = "tag-red" if sc_info["is_ai"] else "tag-green"
                        nm = analysis["image_names"][idx] if idx < len(analysis["image_names"]) else f"Ảnh {idx + 1}"
                        with cols[idx % n_cols]:
                            st.image(im, width="stretch")
                            st.markdown(
                                "<div class='thumb-cap'>"
                                f"<span class='thumb-name' title='{html.escape(nm)}'>{html.escape(nm)}</span>"
                                f"<span class='tag-chip {tag_c}' style='padding:1px 7px;font-size:0.71rem;'>{lbl} · {sc_info['pct_ai']:.0f}%</span>"
                                "</div>",
                                unsafe_allow_html=True,
                            )
                if len(analysis["valid_images"]) > 8:
                    st.caption(f"Đang hiển thị 8/{len(analysis['valid_images'])} hình ảnh đầu tiên.")

    # Cot phai (35%): Panel ket qua gon sach (#F8FAFC), tuyet doi khong co tu ngu do an
    with col_r:
        if analysis is None:
            st.markdown(
                "<div class='result-panel'>"
                "<div class='panel-kicker'>Kết quả sàng lọc</div>"
                "<div class='score-hero'>"
                "<span class='score-big' style='color:#94A3B8;'>--%</span>"
                "<span class='lvl-badge lvl-idle'>Chờ phân tích</span>"
                "</div>"
                "<div class='p-track'><div class='p-fill' style='width:0%;'></div></div>"
                "<div class='branch-strip'>"
                "<span>Văn bản: <strong>--</strong></span>"
                "<span>Hình ảnh: <strong>N/A</strong></span>"
                "</div>"
                "<div class='sub-block'>"
                "<div class='panel-kicker'>Dạng nghi vấn</div>"
                "<div class='chip-wrap'><span class='tag-chip tag-neutral'>Chưa có dữ liệu</span></div>"
                "</div>"
                "<div class='sub-block'>"
                "<div class='panel-kicker'>Phong cách bài nộp</div>"
                "<div style='font-size:0.86rem;color:#64748B;'>Dán văn bản hoặc tải tệp bên trái rồi bấm <strong>Phân tích</strong>.</div>"
                "</div></div>",
                unsafe_allow_html=True,
            )
        else:
            prim = analysis["primary"]
            six = analysis["six"]
            overall = prim["pct_ai_overall"]
            lvl_txt, lvl_col, lvl_cls = ALERT_META[prim["alert_level"]]
            bar_col = score_accent_color(overall, is_image_only=analysis["image_only"])

            txt_str = "N/A" if prim["pct_ai_text"] is None else f"{prim['pct_ai_text']:.0f}%"
            img_str = "N/A" if prim["pct_ai_image"] is None else f"{prim['pct_ai_image']:.0f}%"

            # The Dang nghi van (ngon ngu tu nhien)
            trait_chips = []
            for key in config.TASK2_LABELS:
                if prim["task2_flags"].get(key) == 1:
                    lbl_vi, cls = USER_TRAIT_MAP[key]
                    trait_chips.append(f"<span class='tag-chip {cls}'>{lbl_vi}</span>")
            if not trait_chips:
                trait_chips.append("<span class='tag-chip tag-green'>Chưa thấy dấu hiệu AI</span>")

            # The Phong cach bai nop: Tu lam / Hon hop / Bat thuong
            style_lbl, style_cls, style_note = derive_submission_style(prim, six)

            st.markdown(
                "<div class='result-panel'>"
                "<div class='panel-kicker'>Mức độ nghi vấn AI</div>"
                "<div class='score-hero'>"
                f"<span class='score-big'>{overall:.0f}%</span>"
                f"<span class='lvl-badge {lvl_cls}'>Mức {lvl_txt}</span>"
                "</div>"
                "<div class='p-track'>"
                f"<div class='p-fill' style='width:{overall:.1f}%;background:{bar_col};'></div>"
                "</div>"
                "<div class='branch-strip'>"
                f"<span>Văn bản: <strong>{txt_str}</strong></span>"
                f"<span>Hình ảnh: <strong>{img_str}</strong></span>"
                "</div>"
                "<div class='sub-block'>"
                "<div class='panel-kicker'>Dạng nghi vấn</div>"
                "<div class='chip-wrap'>" + "".join(trait_chips) + "</div>"
                "</div>"
                "<div class='sub-block'>"
                "<div class='panel-kicker'>Phong cách bài nộp</div>"
                f"<span class='tag-chip {style_cls}'>{style_lbl}</span>"
                f"<div style='font-size:0.81rem;color:#64748B;margin-top:0.42rem;line-height:1.45;'>{style_note}</div>"
                "</div></div>",
                unsafe_allow_html=True,
            )


def render_tab_algorithms(best_models, ref_data):
    analysis = st.session_state.get("analysis")
    if analysis is None:
        st.info(
            "Chưa có mẫu nào được phân tích. Hãy nhập văn bản hoặc tải tệp ở tab "
            "«Kiểm tra nội dung», sau đó quay lại đây để xem quy trình tổng hợp và suy luận trực tiếp của cả 6 thuật toán."
        )
        return

    six = analysis["six"]
    dt_d, rf_d, rg_d, sv_d = six["dt"], six["rf"], six["ridge"], six["svm"]
    cls_names = ["Thấp", "Trung bình", "Cao"]

    # Khoi dau Tab 2: So do luong 5 buoc tong hop (End-to-End Pipeline) tren mau tu Tab 1
    render_end_to_end_pipeline(analysis)

    # Menu chon 1 trong 6 thuat toan ben duoi duong ke ngan cach
    algo = st.selectbox(
        "Chọn thuật toán để phân tích chi tiết quá trình suy luận trên mẫu mới",
        options=["Decision Tree", "Random Forest", "Ridge Regression", "SVM", "K-Means++", "DBSCAN"],
        key="selected_algo_tab2",
    )

    # 3. Khung hien thi thong nhat 3 phan: Quy trinh -> So lieu mau moi -> So do truc quan
    if algo == "Decision Tree":
        st.markdown("<div class='section-label'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_process_flow([
            ("Vector 137 chiều", "Nhận đặc trưng văn bản & ảnh đã chuẩn hóa."),
            ("Duyệt nút rẽ nhánh", "Kiểm tra tuần tự các điều kiện if/else tại từng nút."),
            ("Chạm nút lá", f"Đi qua {len(dt_d['steps']) - 1} bước rẽ nhánh xuống nút lá cuối."),
            ("Xuất dự đoán", f"Chọn lớp có tỷ lệ mẫu cao nhất: {cls_names[dt_d['pred_cls']]}"),
        ])

        st.markdown("<div class='section-label'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        leaf = dt_d["steps"][-1]
        st.markdown(
            "<div class='kpi-row'>"
            f"<div class='kpi-card'><div class='kpi-label'>Nhãn dự đoán</div><div class='kpi-val'>{cls_names[dt_d['pred_cls']]}</div><div class='kpi-sub'>Nút lá #{leaf['node_id']}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Xác suất lớp chọn</div><div class='kpi-val'>{max(dt_d['proba'])*100:.1f}%</div><div class='kpi-sub'>Từ {leaf['n_samples']} mẫu tại lá</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Số điều kiện đi qua</div><div class='kpi-val'>{len(dt_d['steps']) - 1} nút</div><div class='kpi-sub'>Từ gốc tới lá</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Phân bổ 3 lớp</div><div class='kpi-val'>{dt_d['proba'][0]*100:.0f} / {dt_d['proba'][1]*100:.0f} / {dt_d['proba'][2]*100:.0f}%</div><div class='kpi-sub'>Thấp / TB / Cao</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-label'>3. Sơ đồ đường đi nút gốc đến nút lá</div>", unsafe_allow_html=True)
        fig = plot_decision_tree_path(dt_d)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif algo == "Random Forest":
        st.markdown("<div class='section-label'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_process_flow([
            ("Vector 137 chiều", "Đưa cùng mẫu mới vào toàn bộ rừng cây."),
            (f"Chạy {rf_d['n_trees']} cây độc lập", "Mỗi cây tự đi theo nhánh con và chọn 1 nhãn."),
            ("Tổng hợp phiếu bầu", "Đếm tỷ lệ phiếu bầu và xác suất trung bình."),
            ("Kết luận cuối", f"Chốt lớp thắng phiếu: {cls_names[rf_d['pred_cls']]}"),
        ])

        st.markdown("<div class='section-label'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        win_v = rf_d["vote_counts"][rf_d["pred_cls"]]
        st.markdown(
            "<div class='kpi-row'>"
            f"<div class='kpi-card'><div class='kpi-label'>Phiếu thắng cuộc</div><div class='kpi-val'>{win_v}/{rf_d['n_trees']} cây</div><div class='kpi-sub'>Chọn mức {cls_names[rf_d['pred_cls']]}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Tỷ lệ bầu chọn</div><div class='kpi-val'>{win_v/rf_d['n_trees']*100:.1f}%</div><div class='kpi-sub'>Độ đồng thuận rừng cây</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Hồi quy % AI (RF)</div><div class='kpi-val'>{rf_d['pct_ai_overall']:.1f}%</div><div class='kpi-sub'>Trung bình các cây hồi quy</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Đặc trưng mạnh nhất</div><div class='kpi-val' style='font-size:0.9rem;'>{html.escape(rf_d['top5_fi'][0][0])}</div><div class='kpi-sub'>Trọng số {rf_d['top5_fi'][0][1]*100:.2f}%</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-label'>3. Biểu đồ phiếu bầu và Top 5 Feature Importance</div>", unsafe_allow_html=True)
        fig = plot_random_forest_votes(rf_d)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif algo == "Ridge Regression":
        st.markdown("<div class='section-label'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_process_flow([
            ("Chuẩn hóa đặc trưng", "Dùng vector x (137 chiều) sau StandardScaler."),
            ("Nhân trọng số L2", "Tính tổng đóng góp từng chiều w^T x với hệ số alpha = 0.1."),
            ("Cộng hệ số chặn b", f"y_thô = {rg_d['wx_sum']:+.2f} + {rg_d['intercept']:.2f} = {rg_d['raw_y']:.2f}."),
            ("Cắt ngưỡng [0, 100]", f"Đầu ra {rg_d['target_name']} = {rg_d['clipped_y']:.1f}%."),
        ])

        st.markdown("<div class='section-label'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='kpi-row'>"
            f"<div class='kpi-card'><div class='kpi-label'>Điểm dự đoán cuối</div><div class='kpi-val'>{rg_d['clipped_y']:.1f}%</div><div class='kpi-sub'>{rg_d['target_name']}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Hệ số chặn (b)</div><div class='kpi-val'>{rg_d['intercept']:.2f}</div><div class='kpi-sub'>Mức nền tập train</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Tổng w^T x</div><div class='kpi-val'>{rg_d['wx_sum']:+.2f}</div><div class='kpi-sub'>Độ dịch do mẫu mới</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Giá trị thô y_hat</div><div class='kpi-val'>{rg_d['raw_y']:.2f}</div><div class='kpi-sub'>Trước khi clip [0, 100]</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-label'>3. Mức đóng góp tăng / giảm của từng đặc trưng</div>", unsafe_allow_html=True)
        fig = plot_ridge_contributions(rg_d)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif algo == "SVM":
        st.markdown("<div class='section-label'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_process_flow([
            ("Chiếu vào không gian 137D", "Chuẩn hóa đầu vào khớp lề LinearSVC (C = 0.1)."),
            ("Tính hàm quyết định f(x)", "Đánh giá f_k(x) = w_k^T x + b_k cho từng lớp."),
            ("Đo khoảng cách siêu phẳng", f"Khoảng cách hình học d = {sv_d['signed_dist']:+.3f}."),
            ("Chọn lớp thắng", f"Lớp có f(x) cao nhất: {cls_names[sv_d['pred_cls']]}"),
        ])

        st.markdown("<div class='section-label'>2. Số liệu trên mẫu mới</div>", unsafe_allow_html=True)
        sc = sv_d["scores"]
        st.markdown(
            "<div class='kpi-row'>"
            f"<div class='kpi-card'><div class='kpi-label'>Lớp dự đoán</div><div class='kpi-val'>{cls_names[sv_d['pred_cls']]}</div><div class='kpi-sub'>argmax f_k(x)</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>f(x) Thấp / TB / Cao</div><div class='kpi-val' style='font-size:0.95rem;'>{sc[0]:+.2f} / {sc[1]:+.2f} / {sc[2]:+.2f}</div><div class='kpi-sub'>Giá trị hàm quyết định</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Khoảng cách siêu phẳng</div><div class='kpi-val'>{sv_d['signed_dist']:+.3f}</div><div class='kpi-sub'>d = f(x) / ||w||</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Chuẩn vector ||w||</div><div class='kpi-val'>{sv_d['w_norm']:.3f}</div><div class='kpi-sub'>Độ rộng lề 1/||w|| = {1/max(sv_d['w_norm'],1e-6):.2f}</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-label'>3. Biểu đồ ranh giới, lề SVM và vị trí mẫu mới</div>", unsafe_allow_html=True)
        fig = plot_svm_margin_2d(best_models["task3"], sv_d, analysis["X_scaled"], ref_data)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif algo == "K-Means++":
        km_d = six["kmeans"]
        st.markdown("<div class='section-label'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_process_flow([
            ("Giảm chiều PCA(3)", "Chiếu mẫu 137D xuống 3 thành phần chính."),
            ("Tính khoảng cách Euclid", "Đo khoảng cách tới 3 tâm cụm đã lưu (C1, C2, C3)."),
            ("Tìm tâm gần nhất", f"Cụm C{km_d['cluster_id'] + 1} có khoảng cách nhỏ nhất ({min(km_d['dists']):.2f})."),
            ("Gán nhóm phong cách", CLUSTER_NAMES[km_d["cluster_id"]]),
        ])

        st.markdown("<div class='section-label'>2. Khoảng cách Euclid tới từng tâm cụm</div>", unsafe_allow_html=True)
        ds = km_d["dists"]
        st.markdown(
            "<div class='kpi-row'>"
            f"<div class='kpi-card'><div class='kpi-label'>Cụm gần nhất</div><div class='kpi-val'>Cụm C{km_d['cluster_id'] + 1}</div><div class='kpi-sub'>{CLUSTER_NAMES[km_d['cluster_id']]}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Khoảng cách tới C1</div><div class='kpi-val'>{ds[0]:.3f}</div><div class='kpi-sub'>Nhóm thiên về AI</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Khoảng cách tới C2</div><div class='kpi-val'>{ds[1]:.3f}</div><div class='kpi-sub'>Nhóm thiên về tự viết</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Khoảng cách tới C3</div><div class='kpi-val'>{ds[2]:.3f}</div><div class='kpi-sub'>Nhóm hỗn hợp</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-label'>3. Biểu đồ phân tán K-Means++ và ngôi sao mẫu mới</div>", unsafe_allow_html=True)
        fig = plot_kmeans_scatter(best_models["task4"], km_d, ref_data)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    else:
        db_d = six["dbscan"]
        st.markdown("<div class='section-label'>1. Quy trình xử lý</div>", unsafe_allow_html=True)
        render_process_flow([
            ("Giảm chiều PCA(3)", "Chiếu mẫu mới vào không gian mật độ 3 chiều."),
            (f"Quét bán kính ε = {db_d['eps']:.1f}", f"Đếm số điểm lân cận trong tập huấn luyện: {db_d['n_neighbors_eps']} điểm."),
            (f"So với MinPts = {db_d['min_pts']}", f"Khoảng cách điểm lõi gần nhất = {db_d['nearest_core_dist']:.2f}."),
            ("Kết luận mật độ", "Ngoại lai (-1)" if db_d["is_outlier"] else "Bình thường (Trong cụm lõi)"),
        ])

        st.markdown("<div class='section-label'>2. Số liệu mật độ trên mẫu mới</div>", unsafe_allow_html=True)
        st_lbl = "Ngoại lai (-1)" if db_d["is_outlier"] else "Bình thường"
        st_col = "#EF4444" if db_d["is_outlier"] else "#10B981"
        st.markdown(
            "<div class='kpi-row'>"
            f"<div class='kpi-card'><div class='kpi-label'>Trạng thái DBSCAN</div><div class='kpi-val' style='color:{st_col};'>{st_lbl}</div><div class='kpi-sub'>Nhãn mật độ: {db_d['label']}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Điểm lân cận trong ε</div><div class='kpi-val'>{db_d['n_neighbors_eps']} điểm</div><div class='kpi-sub'>Ngưỡng MinPts = {db_d['min_pts']}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Khoảng cách lõi gần nhất</div><div class='kpi-val'>{db_d['nearest_core_dist']:.3f}</div><div class='kpi-sub'>Bán kính chuẩn ε = {db_d['eps']:.2f}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Nguồn điểm nền</div><div class='kpi-val'>{len(db_d['z3_train'])} mẫu</div><div class='kpi-sub'>{'Tập train thực tế' if ref_data['is_real'] else 'Dữ liệu mẫu dự phòng'}</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-label'>3. Biểu đồ khoanh vùng bán kính ε quanh mẫu mới</div>", unsafe_allow_html=True)
        fig = plot_dbscan_scatter(db_d)
        st.pyplot(fig, width="stretch")
        plt.close(fig)


# ==============================================================================
# 6. Khoi chay ung dung chinh (2 Tab dong bo qua st.session_state)
# ==============================================================================
preprocessors, best_models, backbone, img_preprocess = load_artifacts()
extra_models = load_extra_models()
ref_data = load_reference_training_data()

if "analysis" not in st.session_state:
    st.session_state["analysis"] = None
if "uploader_ver" not in st.session_state:
    st.session_state["uploader_ver"] = 0

tab_user, tab_algos = st.tabs(["Kiểm tra nội dung", "Phân tích 6 thuật toán"])

with tab_user:
    render_tab_user(preprocessors, best_models, extra_models, backbone, img_preprocess, ref_data)

with tab_algos:
    render_tab_algorithms(best_models, ref_data)
