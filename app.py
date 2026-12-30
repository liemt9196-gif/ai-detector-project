import hashlib
import html
import io
import time

import joblib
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

# ==============================================================================
# Cau hinh trang & giao dien web theo khung 01 (Dau vao) - 02 (Ket qua) - 03 (Ra soat)
# ==============================================================================
st.set_page_config(
    page_title="AI Detector — Academic Content Review",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
/* An thanh dieu khien mac dinh cua Streamlit de giao dien gon nhu website thuc te */
[data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="collapsedControl"], [data-testid="stSidebar"] { display: none !important; }
[data-testid="stHeader"] { background: rgba(246, 248, 251, 0.88) !important; height: 2rem !important; }

[data-testid="stAppViewContainer"] {
    background-color: #F6F8FB;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    color: #0F172A;
}
.block-container {
    padding-top: 1.9rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1160px !important;
}

/* Thanh dieu huong tren cung */
.top-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.85rem 1.35rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    margin-bottom: 1.35rem;
}
.nav-brand { display: flex; align-items: center; gap: 0.78rem; }
.nav-title {
    font-size: 1.08rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.nav-sub { font-size: 0.77rem; color: #64748B; margin-top: 2px; }
.nav-right {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    font-size: 0.8rem;
    color: #475569;
    font-weight: 500;
}
.local-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.24rem 0.68rem;
    border-radius: 999px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    font-size: 0.78rem;
    font-weight: 600;
    color: #0F172A;
}
.local-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    display: inline-block;
}

/* Tieu de trang */
.page-head { margin-bottom: 1.05rem; padding: 0 0.15rem; }
.page-h1 {
    font-size: 1.62rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin: 0;
}
.page-desc {
    font-size: 0.9rem;
    color: #64748B;
    margin-top: 0.28rem;
}

/* Dong bo 3 khung the 01, 02, 03 cung 1 ngon ngu thiet ke trang sach */
.st-key-card_01, .st-key-card_03 {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    padding: 1.2rem 1.35rem !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.025) !important;
}
.st-key-card_01 { margin-bottom: 0.2rem !important; }
.st-key-card_03 { margin-top: 0.95rem !important; }

.card-02 {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.025);
    min-height: 494px;
    display: flex;
    flex-direction: column;
}

/* Tieu de muc danh so 01 / 02 / 03 */
.step-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.9rem;
}
.step-left { display: flex; align-items: center; gap: 0.58rem; }
.step-num {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.72rem;
    font-weight: 700;
    color: #1E3A8A;
    background: #EFF6FF;
    border: 1px solid #DBEAFE;
    padding: 0.14rem 0.44rem;
    border-radius: 6px;
    letter-spacing: 0.03em;
}
.step-title {
    font-size: 0.77rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #334155;
}
.step-meta {
    font-size: 0.76rem;
    color: #64748B;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
}

/* O nhap lieu & khung keo tha tep */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 11px !important;
    padding: 0.85rem 0.95rem !important;
    font-size: 0.93rem !important;
    line-height: 1.65 !important;
    color: #0F172A !important;
}
.stTextArea textarea:focus {
    border-color: #1E3A8A !important;
    box-shadow: 0 0 0 2px rgba(30, 58, 138, 0.12) !important;
}
[data-testid="stFileUploader"] section {
    background-color: #F8FAFC !important;
    border: 1.5px dashed #CBD5E1 !important;
    border-radius: 11px !important;
    padding: 0.82rem 1rem !important;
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
    font-size: 0.85rem !important;
    padding: 0.42rem 0.85rem !important;
}

.upload-hint {
    font-size: 0.77rem;
    color: #64748B;
    margin: 0.25rem 0 0.35rem 0;
}

/* The 02: Vong tron ket qua can giua + thanh thanh phan + nhan dac diem */
.gauge-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 0.35rem 0 0.75rem 0;
    border-bottom: 1px solid #F1F5F9;
    margin-bottom: 0.85rem;
}
.gauge-caption {
    font-size: 0.8rem;
    color: #64748B;
    margin-top: 0.35rem;
    font-weight: 500;
}
.alert-line {
    display: flex;
    align-items: center;
    gap: 0.52rem;
    font-size: 0.92rem;
    font-weight: 700;
    margin-bottom: 0.95rem;
}
.status-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}

.metric-row { margin-bottom: 0.8rem; }
.metric-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.86rem;
    margin-bottom: 0.3rem;
}
.metric-label { font-weight: 600; color: #334155; }
.metric-val { font-weight: 700; color: #0F172A; font-variant-numeric: tabular-nums; }
.metric-na { font-weight: 600; color: #94A3B8; font-size: 0.83rem; }
.bar-track {
    width: 100%;
    height: 7px;
    background: #F1F5F9;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill { height: 100%; border-radius: 999px; }

.sub-kicker {
    font-size: 0.76rem;
    font-weight: 700;
    color: #64748B;
    margin: 0.8rem 0 0.45rem 0;
}
.chip-row { display: flex; flex-wrap: wrap; gap: 0.42rem; }
.trait-chip {
    display: inline-block;
    padding: 0.25rem 0.68rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid;
}
.chip-warn { background: #FFF7ED; color: #9A3412; border-color: #FDBA74; }
.chip-ok { background: #ECFDF5; color: #065F46; border-color: #6EE7B7; }
.chip-muted { background: #F8FAFC; color: #64748B; border-color: #E2E8F0; }

/* The 03: Noi dung danh dau cau, tin hieu van phong va hinh anh */
.reader-box {
    background: #FAFBFD;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    padding: 1.05rem 1.2rem;
    font-size: 0.96rem;
    line-height: 1.9;
    color: #1E293B;
    max-height: 430px;
    overflow-y: auto;
    margin-top: 0.75rem;
}
.reader-box p { margin: 0 0 0.9rem 0; }
.reader-box p:last-child { margin-bottom: 0; }
.empty-box {
    background: #FAFBFD;
    border: 1px dashed #CBD5E1;
    border-radius: 11px;
    padding: 1.15rem 1.2rem;
    font-size: 0.89rem;
    color: #64748B;
    margin-top: 0.75rem;
}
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
.legend-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 1.1rem;
    font-size: 0.8rem;
    color: #475569;
    margin-top: 0.75rem;
}
.legend-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 0.38rem;
    vertical-align: middle;
}

.sent-item {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 3.5px solid;
    border-radius: 9px;
    padding: 0.65rem 0.88rem;
    margin-top: 0.55rem;
}
.sent-text { font-size: 0.86rem; color: #1E293B; line-height: 1.5; margin-bottom: 0.28rem; }
.sent-meta { font-size: 0.76rem; color: #64748B; display: flex; justify-content: space-between; gap: 0.6rem; flex-wrap: wrap; }

.signal-card {
    background: #FAFBFD;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    padding: 0.95rem 1.1rem;
    margin-top: 0.75rem;
}
.reason-list { margin: 0.45rem 0 0 0; padding-left: 1.1rem; color: #334155; font-size: 0.87rem; line-height: 1.65; }
.reason-list li { margin-bottom: 0.4rem; }

.clean-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    margin-top: 0.75rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    overflow: hidden;
}
.clean-table th {
    text-align: left;
    font-size: 0.73rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    background: #F8FAFC;
    padding: 0.62rem 0.85rem;
    border-bottom: 1px solid #E2E8F0;
}
.clean-table td {
    padding: 0.58rem 0.85rem;
    border-bottom: 1px solid #F1F5F9;
    color: #0F172A;
    vertical-align: middle;
}
.clean-table tr:last-child td { border-bottom: none; }

/* Khung anh xem truoc dong deu chieu cao trong muc 03 */
[data-testid="stImage"] img {
    height: 185px;
    width: 100%;
    object-fit: contain;
    background: #FAFBFD;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 6px;
}
.img-meta-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.52rem 0.68rem;
    margin-top: -0.35rem;
    margin-bottom: 0.8rem;
}
.img-meta-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.79rem;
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
    font-size: 0.78rem;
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
.img-status-chip {
    display: inline-block;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    white-space: nowrap;
}

.footer-note {
    text-align: center;
    font-size: 0.8rem;
    color: #94A3B8;
    margin-top: 1.35rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
DOC_EXTS = (".docx", ".pdf")

TASK2_DISPLAY = {
    "Co_van_ban_AI": ("Văn bản AI", "warn"),
    "Co_anh_AI": ("Hình ảnh AI", "warn"),
    "Tu_lam_goc": ("Nội dung tự viết", "ok"),
    "Tron_lan_nguoi_AI": ("Người và AI pha trộn", "warn"),
}

ALERT_META = {
    0: ("Mức cảnh báo thấp", "#0F766E"),
    1: ("Mức cảnh báo trung bình", "#B45309"),
    2: ("Mức cảnh báo cao", "#C2410C"),
}

IMAGE_VERDICT_META = {
    0: ("Khả năng cao là ảnh thật", "#0F766E"),
    1: ("Có dấu hiệu ảnh AI hoặc chỉnh sửa", "#B45309"),
    2: ("Khả năng cao là ảnh AI", "#C2410C"),
}

STYLE_PROFILES = {
    0: ("Thiên về văn phong AI", "Cấu trúc câu đều, sử dụng nhiều mẫu liên kết lập luận khuôn mẫu."),
    1: ("Thiên về văn phong tự viết", "Độ dài câu linh hoạt và cách diễn đạt đa dạng tự nhiên."),
    2: ("Văn phong trung gian / pha trộn", "Kết hợp giữa diễn đạt tự nhiên và các đoạn mang cấu trúc khuôn mẫu."),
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

LOGO_SVG = (
    "<svg width='32' height='32' viewBox='0 0 32 32' fill='none'>"
    "<circle cx='16' cy='16' r='14' fill='#EFF6FF' stroke='#1E3A8A' stroke-width='2'/>"
    "<circle cx='16' cy='16' r='6' fill='#1E3A8A'/>"
    "<circle cx='16' cy='16' r='2.4' fill='#FFFFFF'/>"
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
# 2. Tach van ban va hinh anh tu .docx / .pdf va anh tai len truc tiep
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
    """Uoc luong % AI cho tung anh rieng le tu nhanh MobileNetV2 + PCA."""
    if embs is None or len(embs) == 0:
        return []

    n = len(embs)
    pca = preprocessors["image_pca"]
    scaler = preprocessors["final_scaler"]
    # voi 1 anh don le, dung mean_std cua tap train de tranh lech do std = 0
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
    """Suy luan rieng cho che do chi kiem tra anh (dong bo voi diem tung anh)."""
    if per_img_scores is None:
        per_img_scores = score_individual_images(embs, preprocessors, best_models)

    pct_ai_image = float(np.mean([item["pct_ai"] for item in per_img_scores]))
    # gan co Co_anh_AI theo nguong 50% (dat ROC-AUC 0.959 tren tap test)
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


# ==============================================================================
# 4. Ham hien thi bieu do tron, highlight cau, tin hieu van phong va luoi anh
# ==============================================================================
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


def build_center_donut_svg(pct, color, idle=False):
    radius = 48
    circ = 2.0 * np.pi * radius
    if idle:
        return (
            f"<svg width='122' height='122' viewBox='0 0 122 122'>"
            f"<circle cx='61' cy='61' r='{radius}' fill='none' stroke='#E2E8F0' stroke-width='9' stroke-dasharray='7 6'/>"
            f"<text x='61' y='67' text-anchor='middle' font-size='24' font-weight='800' fill='#94A3B8'>--%</text>"
            f"</svg>"
        )
    filled = circ * (max(0.0, min(100.0, pct)) / 100.0)
    return (
        f"<svg width='122' height='122' viewBox='0 0 122 122'>"
        f"<circle cx='61' cy='61' r='{radius}' fill='none' stroke='#F1F5F9' stroke-width='9.5'/>"
        f"<circle cx='61' cy='61' r='{radius}' fill='none' stroke='{color}' stroke-width='9.5' "
        f"stroke-linecap='round' stroke-dasharray='{filled:.1f} {circ:.1f}' "
        f"transform='rotate(-90 61 61)'/>"
        f"<text x='61' y='68' text-anchor='middle' font-size='26' font-weight='800' fill='#0F172A'>{pct:.0f}%</text>"
        f"</svg>"
    )


def analyze_sentences(raw_text, mean_sent_len):
    paragraphs = [p.strip() for p in raw_text.splitlines() if p.strip()]
    if not paragraphs:
        return "<div class='empty-box'>Không tìm thấy nội dung văn bản để phân tích.</div>", 0, 0, 0, []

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
    reader_html = "<div class='reader-box'>" + "".join(html_paragraphs) + "</div>"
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
            f"CV = {stat_map['cv_sentence_len']:.2f}), dấu hiệu thường gặp ở văn bản AI."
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
            f"Đánh dấu {n_high} câu cần chú ý (cam) và {n_mid} câu cần xem xét (vàng)."
        )

    if has_image == 1:
        extra = (
            f" (đã bỏ qua {skipped_small} biểu tượng nhỏ < {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px)"
            if skipped_small
            else ""
        )
        reasons.append(
            f"Phân tích {n_images} hình ảnh{extra}; tỷ lệ ảnh AI ước tính {result['pct_ai_image']:.1f}%."
        )
    else:
        reasons.append(
            "Tài liệu không chứa hình ảnh phù hợp, kết quả được tính riêng trên phần văn bản."
        )

    return reasons


def generate_oral_questions(result, has_image):
    # giu ham cho bo kiem thu tu dong
    return [
        "Giải thích luận điểm chính bằng lời của bạn ở các câu được đánh dấu.",
        "Trình bày nguồn dữ liệu và cách tạo các hình minh họa trong bài.",
    ]


def render_image_section(valid_images, image_names, per_img_scores, skipped_small_count):
    if skipped_small_count > 0:
        st.caption(f"Đã bỏ qua {skipped_small_count} biểu tượng nhỏ hơn {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px.")

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
    preview_limit = 12
    shown_imgs = valid_images[:preview_limit]
    n_cols = 2 if len(shown_imgs) <= 2 else (3 if len(shown_imgs) <= 6 else 4)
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

    rows_html = []
    for idx, im in enumerate(valid_images):
        name = image_names[idx] if idx < len(image_names) else f"Ảnh {idx + 1}"
        sc = per_img_scores[idx]["pct_ai"]
        st_lbl = image_status_label(sc)
        chip_css = image_chip_style(sc)
        rows_html.append(
            "<tr>"
            f"<td style='font-weight:600;'>{html.escape(name)}</td>"
            f"<td style='color:#64748B;'>{im.size[0]}×{im.size[1]} px</td>"
            f"<td style='text-align:right;font-weight:700;font-variant-numeric:tabular-nums;'>{sc:.1f}%</td>"
            f"<td style='text-align:right;'><span class='img-status-chip' style='{chip_css}'>{st_lbl}</span></td>"
            "</tr>"
        )
    st.markdown(
        "<table class='clean-table'>"
        "<thead><tr>"
        "<th>Hình ảnh</th>"
        "<th>Kích thước</th>"
        "<th style='text-align:right;'>Tỷ lệ AI</th>"
        "<th style='text-align:right;'>Nhận định</th>"
        "</tr></thead>"
        "<tbody>" + "".join(rows_html) + "</tbody>"
        "</table>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# 5. Khoi tao trang thai & giao dien chinh
# ==============================================================================
preprocessors, best_models, backbone, img_preprocess = load_artifacts()

if "pasted_text" not in st.session_state:
    st.session_state["pasted_text"] = ""
if "text_analyzed" not in st.session_state:
    st.session_state["text_analyzed"] = False
if "review_tab" not in st.session_state:
    st.session_state["review_tab"] = "Đánh dấu câu"
if "last_result_kind" not in st.session_state:
    st.session_state["last_result_kind"] = "idle"


def clear_text_input():
    st.session_state["pasted_text"] = ""
    st.session_state["text_analyzed"] = False


def on_input_mode_change():
    if st.session_state.get("input_mode") == "Hình ảnh":
        st.session_state["review_tab"] = "Hình ảnh"
    else:
        st.session_state["review_tab"] = "Đánh dấu câu"


# Thanh header tren cung
st.markdown(
    "<div class='top-nav'>"
    "<div class='nav-brand'>"
    + LOGO_SVG
    + "<div>"
    "<div class='nav-title'>AI Detector</div>"
    "<div class='nav-sub'>Academic Content Review</div>"
    "</div></div>"
    "<div class='nav-right'>"
    "<span>Hỗ trợ tiếng Việt</span>"
    "<span class='local-pill'><span class='local-dot'></span>Local</span>"
    "</div></div>",
    unsafe_allow_html=True,
)

# Tieu de trang
st.markdown(
    "<div class='page-head'>"
    "<div class='page-h1'>Kiểm tra nội dung</div>"
    "<div class='page-desc'>Phân tích văn bản và hình ảnh trong báo cáo học thuật.</div>"
    "</div>",
    unsafe_allow_html=True,
)

# Hang chinh: The 01 (Noi dung dau vao) | The 02 (Ket qua phan tich)
col_01, col_02 = st.columns([1.32, 1.0], gap="large")

raw_text = ""
valid_images = []
image_names = []
skipped_small_count = 0
source_name = ""
parse_s = 0.0
ready_to_run = False
input_mode = "Văn bản & tài liệu"

with col_01:
    with st.container(border=False, key="card_01"):
        st.markdown(
            "<div class='step-head'>"
            "<div class='step-left'>"
            "<span class='step-num'>01</span>"
            "<span class='step-title'>NỘI DUNG ĐẦU VÀO</span>"
            "</div></div>",
            unsafe_allow_html=True,
        )

        input_mode = st.segmented_control(
            "Loại đầu vào",
            options=["Văn bản & tài liệu", "Hình ảnh"],
            default="Văn bản & tài liệu",
            selection_mode="single",
            required=True,
            label_visibility="collapsed",
            key="input_mode",
            on_change=on_input_mode_change,
        )

        if input_mode == "Hình ảnh":
            st.markdown(
                "<div class='upload-hint' style='margin-top:0.55rem;'>"
                "Tải lên một hoặc nhiều tệp ảnh (PNG, JPG, JPEG, WEBP) để kiểm tra riêng từng ảnh."
                "</div>",
                unsafe_allow_html=True,
            )

            direct_imgs = st.file_uploader(
                "Tải ảnh lên (PNG, JPG, JPEG, WEBP)",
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
                st.markdown(
                    "<div style='font-size:0.8rem;color:#94A3B8;margin-top:0.6rem;'>0 ảnh đã chọn</div>",
                    unsafe_allow_html=True,
                )
        else:
            pasted = st.text_area(
                "Văn bản tiếng Việt",
                key="pasted_text",
                height=195,
                label_visibility="collapsed",
                placeholder="Dán văn bản tiếng Việt vào đây...",
            )

            st.markdown(
                "<div class='upload-hint'>Tải tệp lên · DOCX, PDF, PNG, JPG</div>",
                unsafe_allow_html=True,
            )

            uploaded_files = st.file_uploader(
                "Tải tệp lên (DOCX, PDF, PNG, JPG, WEBP)",
                type=["docx", "pdf", "png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key="doc_and_img_uploader",
            )

            word_count = len(pasted.split()) if pasted.strip() else 0
            f_cnt, f_clr, f_go = st.columns([2.1, 0.85, 1.25], vertical_alignment="center")
            f_cnt.markdown(
                f"<div style='font-size:0.82rem;color:#64748B;font-variant-numeric:tabular-nums;'>{word_count} từ</div>",
                unsafe_allow_html=True,
            )
            f_clr.button("Xóa", width="stretch", on_click=clear_text_input)
            if f_go.button("Kiểm tra", type="primary", width="stretch"):
                if pasted.strip():
                    st.session_state["text_analyzed"] = True
                elif not uploaded_files:
                    st.warning("Vui lòng dán văn bản hoặc tải tệp lên trước khi kiểm tra.")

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
                    source_name = f"Văn bản + {len(valid_images)} ảnh" if valid_images else "Văn bản nhập trực tiếp"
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
                source_name = "Văn bản nhập trực tiếp"
                ready_to_run = True

# Chay suy luan neu co dau vao hop le
has_text = bool(raw_text.strip())
has_uploaded_images = len(valid_images) > 0

result_kind = "idle"
result = None
img_res = None
raw_stats = None
clean_text = ""
reader_html = ""
n_total = 0
n_mid = 0
n_high = 0
scored_items = []
reasons = []
per_img_scores = []
infer_s = 0.0

if ready_to_run:
    if not has_text and not has_uploaded_images:
        with col_01:
            st.error("Không tìm thấy nội dung chữ hoặc hình ảnh hợp lệ trong tệp này.")
    else:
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
            result_kind = "multimodal" if has_image == 1 else "text"
        else:
            img_res = run_image_only_inference(embs, preprocessors, best_models, per_img_scores=per_img_scores)
            infer_s = time.perf_counter() - t0
            result_kind = "image_only"

# Tu dong chuyen tab mac dinh o Muc 03 khi chuyen giua che do van ban va chi anh
if result_kind != st.session_state["last_result_kind"]:
    if result_kind == "image_only":
        st.session_state["review_tab"] = "Hình ảnh"
    elif result_kind in ("text", "multimodal"):
        st.session_state["review_tab"] = "Đánh dấu câu"
    st.session_state["last_result_kind"] = result_kind

# ---------------- THE 02: KET QUA PHAN TICH ----------------
with col_02:
    if result_kind in ("text", "multimodal"):
        overall_pct = result["pct_ai_overall"]
        text_pct = result["pct_ai_text"]
        alert_label, alert_color = ALERT_META[result["alert_level"]]
        donut_svg = build_center_donut_svg(overall_pct, pct_color(overall_pct))

        text_bar_html = (
            "<div class='metric-row'>"
            f"<div class='metric-top'><span class='metric-label'>Văn bản AI</span>"
            f"<span class='metric-val'>{text_pct:.0f}%</span></div>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{text_pct:.1f}%;background:{pct_color(text_pct)};'></div></div>"
            "</div>"
        )
        if result["pct_ai_image"] is not None:
            img_pct = result["pct_ai_image"]
            img_bar_html = (
                "<div class='metric-row'>"
                f"<div class='metric-top'><span class='metric-label'>Hình ảnh AI</span>"
                f"<span class='metric-val'>{img_pct:.0f}%</span></div>"
                f"<div class='bar-track'><div class='bar-fill' style='width:{img_pct:.1f}%;background:{image_pct_color(img_pct)};'></div></div>"
                "</div>"
            )
        else:
            img_bar_html = (
                "<div class='metric-row'>"
                "<div class='metric-top'><span class='metric-label'>Hình ảnh AI</span>"
                "<span class='metric-na'>N/A</span></div>"
                "</div>"
            )

        active_chips = []
        for key in config.TASK2_LABELS:
            if result["task2_flags"][key] == 1:
                lbl_vi, tone = TASK2_DISPLAY[key]
                cls = "chip-ok" if tone == "ok" else "chip-warn"
                active_chips.append(f"<span class='trait-chip {cls}'>{lbl_vi}</span>")
        if not active_chips:
            active_chips.append("<span class='trait-chip chip-muted'>Chưa phát hiện dấu hiệu rõ</span>")

        caption_txt = "Tỷ lệ AI tổng hợp" if result_kind == "multimodal" else "Tỷ lệ AI ước tính"
        st.markdown(
            "<div class='card-02'>"
            "<div class='step-head'>"
            "<div class='step-left'>"
            "<span class='step-num'>02</span>"
            "<span class='step-title'>KẾT QUẢ PHÂN TÍCH</span>"
            "</div></div>"
            "<div class='gauge-wrap'>"
            + donut_svg
            + f"<div class='gauge-caption'>{caption_txt}</div>"
            "</div>"
            f"<div class='alert-line' style='color:{alert_color};'>"
            f"<span class='status-dot' style='background:{alert_color};'></span>{alert_label}"
            "</div>"
            + text_bar_html
            + img_bar_html
            + "<div class='sub-kicker'>Đặc điểm nội dung</div>"
            "<div class='chip-row'>" + "".join(active_chips) + "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    elif result_kind == "image_only":
        img_pct = img_res["pct_ai_image"]
        v_label, v_color = IMAGE_VERDICT_META[img_res["img_level"]]
        donut_svg = build_center_donut_svg(img_pct, image_pct_color(img_pct))

        chip_html = (
            "<span class='trait-chip chip-warn'>Hình ảnh AI</span>"
            if img_res["co_anh_ai"] == 1
            else "<span class='trait-chip chip-ok'>Ảnh thật / tự chụp</span>"
        )

        st.markdown(
            "<div class='card-02'>"
            "<div class='step-head'>"
            "<div class='step-left'>"
            "<span class='step-num'>02</span>"
            "<span class='step-title'>KẾT QUẢ PHÂN TÍCH</span>"
            "</div></div>"
            "<div class='gauge-wrap'>"
            + donut_svg
            + "<div class='gauge-caption'>Tỷ lệ ảnh AI ước tính</div>"
            "</div>"
            f"<div class='alert-line' style='color:{v_color};'>"
            f"<span class='status-dot' style='background:{v_color};'></span>{v_label}"
            "</div>"
            "<div class='metric-row'>"
            "<div class='metric-top'><span class='metric-label'>Văn bản AI</span>"
            "<span class='metric-na'>N/A</span></div>"
            "</div>"
            "<div class='metric-row'>"
            f"<div class='metric-top'><span class='metric-label'>Hình ảnh AI ({len(valid_images)} ảnh)</span>"
            f"<span class='metric-val'>{img_pct:.0f}%</span></div>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{img_pct:.1f}%;background:{image_pct_color(img_pct)};'></div></div>"
            "</div>"
            "<div class='sub-kicker'>Đặc điểm nội dung</div>"
            f"<div class='chip-row'>{chip_html}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    else:
        idle_donut = build_center_donut_svg(0.0, "#94A3B8", idle=True)
        st.markdown(
            "<div class='card-02'>"
            "<div class='step-head'>"
            "<div class='step-left'>"
            "<span class='step-num'>02</span>"
            "<span class='step-title'>KẾT QUẢ PHÂN TÍCH</span>"
            "</div></div>"
            "<div class='gauge-wrap'>"
            + idle_donut
            + "<div class='gauge-caption'>Chờ nội dung để phân tích</div>"
            "</div>"
            "<div class='alert-line' style='color:#64748B;'>"
            "<span class='status-dot' style='background:#CBD5E1;'></span>Chưa có kết quả"
            "</div>"
            "<div class='metric-row'>"
            "<div class='metric-top'><span class='metric-label'>Văn bản AI</span>"
            "<span class='metric-na'>--</span></div>"
            "<div class='bar-track'><div class='bar-fill' style='width:0%;'></div></div>"
            "</div>"
            "<div class='metric-row'>"
            "<div class='metric-top'><span class='metric-label'>Hình ảnh AI</span>"
            "<span class='metric-na'>N/A</span></div>"
            "</div>"
            "<div class='sub-kicker'>Đặc điểm nội dung</div>"
            "<div class='chip-row'><span class='trait-chip chip-muted'>Chưa phân tích</span></div>"
            "</div>",
            unsafe_allow_html=True,
        )

# ---------------- THE 03: CHI TIET RA SOAT (TOAN CHIEU RONG) ----------------
with st.container(border=False, key="card_03"):
    meta_html = ""
    if result_kind in ("text", "multimodal"):
        n_words = len(clean_text.split())
        img_part = f" · {len(valid_images)} ảnh" if has_uploaded_images else ""
        meta_html = f"<span class='step-meta'>{html.escape(source_name)} · {n_words} từ · {n_total} câu{img_part} · {(parse_s + infer_s):.2f}s</span>"
    elif result_kind == "image_only":
        meta_html = f"<span class='step-meta'>{html.escape(source_name)} · {len(valid_images)} ảnh · {(parse_s + infer_s):.2f}s</span>"

    st.markdown(
        "<div class='step-head'>"
        "<div class='step-left'>"
        "<span class='step-num'>03</span>"
        "<span class='step-title'>CHI TIẾT RÀ SOÁT</span>"
        "</div>"
        + meta_html
        + "</div>",
        unsafe_allow_html=True,
    )

    review_tab = st.segmented_control(
        "Mục chi tiết rà soát",
        options=["Đánh dấu câu", "Tín hiệu văn phong", "Hình ảnh"],
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        key="review_tab",
    )

    if review_tab == "Đánh dấu câu":
        if result_kind in ("text", "multimodal"):
            n_low = max(0, n_total - n_high - n_mid)
            st.markdown(reader_html, unsafe_allow_html=True)
            st.markdown(
                "<div class='legend-bar'>"
                f"<span><span class='legend-dot' style='background:#EA580C;'></span>Cam: Cần chú ý ({n_high})</span>"
                f"<span><span class='legend-dot' style='background:#D97706;'></span>Vàng: Cần xem xét ({n_mid})</span>"
                f"<span><span class='legend-dot' style='background:#CBD5E1;'></span>Tự nhiên ({n_low})</span>"
                "<span style='margin-left:auto;color:#94A3B8;'>Di chuột vào câu tô màu để xem lý do</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            if scored_items:
                st.markdown(
                    "<div class='sub-kicker' style='margin-top:1rem;'>Các câu nổi bật cần chú ý</div>",
                    unsafe_allow_html=True,
                )
                items_html = []
                for sc, level, sent_txt, sent_reasons in scored_items[:5]:
                    b_col = "#EA580C" if level == "high" else "#D97706"
                    lvl_lbl = "Cần chú ý" if level == "high" else "Cần xem xét"
                    short_q = sent_txt if len(sent_txt) <= 220 else sent_txt[:217] + "..."
                    items_html.append(
                        f"<div class='sent-item' style='border-left-color:{b_col};'>"
                        f"<div class='sent-text'>\"{html.escape(short_q)}\"</div>"
                        f"<div class='sent-meta'>"
                        f"<span><strong>{lvl_lbl} ({int(round(sc * 100))}%)</strong></span>"
                        f"<span>{html.escape('; '.join(sent_reasons))}</span>"
                        f"</div></div>"
                    )
                st.markdown("".join(items_html), unsafe_allow_html=True)
        else:
            st.markdown(
                "<div class='empty-box'>Câu có dấu hiệu cần xem xét sẽ được tô màu tại đây.</div>"
                "<div class='legend-bar'>"
                "<span><span class='legend-dot' style='background:#EA580C;'></span>Cam: Cần chú ý</span>"
                "<span><span class='legend-dot' style='background:#D97706;'></span>Vàng: Cần xem xét</span>"
                "</div>",
                unsafe_allow_html=True,
            )

    elif review_tab == "Tín hiệu văn phong":
        if result_kind in ("text", "multimodal"):
            style_title, style_desc = STYLE_PROFILES[result["cluster_id"]]
            c_sig, c_tbl = st.columns([1.15, 1.0], gap="large")
            with c_sig:
                reason_li = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
                st.markdown(
                    "<div class='signal-card'>"
                    "<div style='font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;'>Nhóm văn phong</div>"
                    f"<div style='font-size:0.95rem;font-weight:700;color:#0F172A;margin-top:0.2rem;'>{style_title}</div>"
                    f"<div style='font-size:0.83rem;color:#64748B;margin-top:0.15rem;margin-bottom:0.75rem;'>{style_desc}</div>"
                    "<div style='font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;'>Tín hiệu ghi nhận</div>"
                    f"<ul class='reason-list'>{reason_li}</ul>"
                    "</div>",
                    unsafe_allow_html=True,
                )
            with c_tbl:
                stat_rows = "".join(
                    "<tr>"
                    f"<td>{STAT_LABELS_VI[k]}</td>"
                    f"<td style='text-align:right;font-weight:700;font-variant-numeric:tabular-nums;'>{float(v):.4f}</td>"
                    "</tr>"
                    for k, v in zip(TEXT_STAT_NAMES, raw_stats)
                )
                st.markdown(
                    "<table class='clean-table'>"
                    "<thead><tr><th>Chỉ số văn phong</th><th style='text-align:right;'>Giá trị</th></tr></thead>"
                    f"<tbody>{stat_rows}</tbody>"
                    "</table>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div class='empty-box'>Các tín hiệu hành văn tiếng Việt và chỉ số văn phong sẽ hiển thị tại đây sau khi phân tích văn bản.</div>",
                unsafe_allow_html=True,
            )

    else:
        if has_uploaded_images:
            render_image_section(valid_images, image_names, per_img_scores, skipped_small_count)
        else:
            st.markdown(
                "<div class='empty-box'>Hình ảnh tải lên hoặc trích xuất từ tệp DOCX, PDF sẽ hiển thị và chấm điểm riêng từng ảnh tại đây.</div>",
                unsafe_allow_html=True,
            )

# Chan trang
st.markdown(
    "<div class='footer-note'>Kết quả chỉ hỗ trợ giảng viên rà soát và đánh giá.</div>",
    unsafe_allow_html=True,
)
