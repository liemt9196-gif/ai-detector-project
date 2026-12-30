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
# Cau hinh trang & CSS mo phong bo cuc 2 cot dac trung cua GPTZero
# ==============================================================================
st.set_page_config(
    page_title="AI Content Screening — Giao diện kiểu GPTZero",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
/* An nut Deploy mac dinh de giao dien sach nhu san pham hoan chinh */
[data-testid="stAppDeployButton"], .stDeployButton { display: none !important; }
[data-testid="stHeader"] { background: rgba(249, 250, 251, 0.92) !important; }
[data-testid="stAppViewContainer"] { background-color: #F9FAFB; }
[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E5E7EB; }
.block-container { padding-top: 3.3rem; padding-bottom: 2.2rem; max-width: 1320px; }

/* Thanh tieu de mong kieu GPTZero */
.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding-bottom: 0.85rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid #E5E7EB;
}
.brand-wrap { display: flex; align-items: baseline; gap: 0.65rem; flex-wrap: wrap; }
.brand-name {
    font-size: 1.42rem;
    font-weight: 800;
    color: #111827;
    letter-spacing: -0.02em;
}
.brand-tag {
    font-size: 0.84rem;
    color: #6B7280;
    font-weight: 500;
}
.topbar-pill {
    font-size: 0.78rem;
    font-weight: 600;
    color: #374151;
    background: #FFFFFF;
    border: 1px solid #D1D5DB;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
}

/* The trang kieu giay doc ben trai & bang ket qua ben phai */
.gz-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 0.95rem;
}
.gz-doc-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding-bottom: 0.75rem;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid #F3F4F6;
}
.gz-doc-title { font-size: 0.98rem; font-weight: 700; color: #111827; }
.gz-doc-meta { font-size: 0.8rem; color: #6B7280; font-variant-numeric: tabular-nums; }

.gz-legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.8rem;
    color: #4B5563;
    margin-bottom: 0.85rem;
}
.gz-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 4px;
    vertical-align: middle;
}

/* Noi dung van ban highlight dac trung cua GPTZero (vang am & cam do) */
.gz-reader {
    font-size: 0.98rem;
    line-height: 1.9;
    color: #1F2937;
    max-height: 560px;
    overflow-y: auto;
    padding-right: 0.35rem;
}
.gz-reader p { margin: 0 0 0.95rem 0; }
.gz-reader p:last-child { margin-bottom: 0; }
.hl-high {
    background-color: #FED7AA;
    border-bottom: 2px solid #EA580C;
    padding: 1px 3px;
    border-radius: 3px;
}
.hl-mid {
    background-color: #FEF3C7;
    border-bottom: 2px solid #F59E0B;
    padding: 1px 3px;
    border-radius: 3px;
}

/* Bang ket qua ben phai: Vong tron ty le + Ket luan */
.verdict-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 0.9rem;
}
.verdict-kicker {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6B7280;
    margin-bottom: 0.2rem;
}
.verdict-headline {
    font-size: 1.12rem;
    font-weight: 800;
    line-height: 1.28;
    margin-bottom: 0.28rem;
}
.verdict-desc { font-size: 0.83rem; color: #4B5563; line-height: 1.48; }

.section-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #6B7280;
    margin: 0.8rem 0 0.45rem 0;
}

/* Thanh phan bo 3 doan (Nghi cao / Nghi vua / It dau hieu) */
.seg-track {
    display: flex;
    width: 100%;
    height: 9px;
    border-radius: 999px;
    overflow: hidden;
    background: #E5E7EB;
    margin-bottom: 0.35rem;
}
.seg-caption {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: #4B5563;
    font-variant-numeric: tabular-nums;
}

/* Thanh nhanh Text / Image */
.branch-row { margin-bottom: 0.65rem; }
.branch-row:last-child { margin-bottom: 0; }
.branch-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.86rem;
    margin-bottom: 0.25rem;
}
.branch-name { font-weight: 600; color: #1F2937; }
.branch-val { font-weight: 700; color: #111827; font-variant-numeric: tabular-nums; }
.branch-val-na { font-weight: 700; color: #6B7280; font-size: 0.84rem; }
.bar-track {
    width: 100%;
    height: 6px;
    background: #F3F4F6;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill { height: 100%; border-radius: 999px; }

/* The 4 nhan Task 2 */
.badge-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.3rem; }
.badge {
    display: inline-block;
    padding: 0.25rem 0.62rem;
    border-radius: 999px;
    font-size: 0.79rem;
    font-weight: 600;
    border: 1px solid;
}
.badge-on-warn { background: #FFF7ED; color: #9A3412; border-color: #FDBA74; }
.badge-on-ok { background: #ECFDF5; color: #065F46; border-color: #6EE7B7; }
.badge-off { background: #F9FAFB; color: #9CA3AF; border-color: #E5E7EB; }

/* Top cau nghi van kieu GPTZero */
.top-sent-card {
    background: #FAFAFA;
    border: 1px solid #E5E7EB;
    border-left: 4px solid;
    border-radius: 8px;
    padding: 0.65rem 0.8rem;
    margin-bottom: 0.55rem;
}
.top-sent-card:last-child { margin-bottom: 0; }
.top-sent-quote { font-size: 0.85rem; color: #1F2937; line-height: 1.5; margin-bottom: 0.3rem; }
.top-sent-meta { font-size: 0.76rem; color: #6B7280; display: flex; justify-content: space-between; gap: 0.5rem; flex-wrap: wrap; }

/* Ly do & cau hoi van dap */
.reason-list { margin: 0.2rem 0 0 0; padding-left: 1.1rem; color: #374151; font-size: 0.85rem; line-height: 1.58; }
.reason-list li { margin-bottom: 0.4rem; }
.q-item {
    display: flex;
    gap: 0.6rem;
    align-items: flex-start;
    margin-bottom: 0.6rem;
    font-size: 0.86rem;
    color: #1F2937;
    line-height: 1.5;
}
.q-item:last-child { margin-bottom: 0; }
.q-num {
    flex-shrink: 0;
    width: 21px;
    height: 21px;
    border-radius: 999px;
    background: #111827;
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 1px;
}

.disclaimer-bar {
    font-size: 0.79rem;
    color: #6B7280;
    background: #F9FAFB;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 0.55rem 0.75rem;
    margin-top: 0.7rem;
    line-height: 1.45;
}

/* Khung xem truoc anh dong deu chieu cao */
[data-testid="stImage"] img {
    height: 145px;
    width: 100%;
    object-fit: contain;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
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
        "Thiên về Tự viết (Mức Thấp)",
        "#0F766E",
        "Ít tín hiệu bất thường theo phân loại trực tiếp LinearSVC (Task 3). Giảng viên có thể chấm bình thường.",
    ),
    1: (
        "Pha trộn Người & AI (Mức Trung bình)",
        "#D97706",
        "Có dấu hiệu kết hợp giữa tự viết và nội dung sinh tự động (Task 3). Nên xem các câu tô màu vàng/cam và hỏi nhanh.",
    ),
    2: (
        "Nghi vấn nội dung AI cao (Mức Cao)",
        "#EA580C",
        "Nhiều tín hiệu văn phong và đặc trưng nghi vấn AI ở mức cao (Task 3). Khuyến nghị trao đổi trực tiếp qua bộ câu hỏi vấn đáp.",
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


def build_donut_svg(pct, color):
    radius = 34
    circ = 2.0 * np.pi * radius
    filled = circ * (max(0.0, min(100.0, pct)) / 100.0)
    return (
        f"<svg width='86' height='86' viewBox='0 0 86 86' style='flex-shrink:0;'>"
        f"<circle cx='43' cy='43' r='{radius}' fill='none' stroke='#F3F4F6' stroke-width='8'/>"
        f"<circle cx='43' cy='43' r='{radius}' fill='none' stroke='{color}' stroke-width='8' "
        f"stroke-linecap='round' stroke-dasharray='{filled:.1f} {circ:.1f}' "
        f"transform='rotate(-90 43 43)'/>"
        f"<text x='43' y='41' text-anchor='middle' font-size='15' font-weight='800' fill='#111827'>{pct:.0f}%</text>"
        f"<text x='43' y='55' text-anchor='middle' font-size='9.5' font-weight='600' fill='#6B7280'>AI</text>"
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
# 5. Giao dien chinh 2 cot kieu GPTZero
# ==============================================================================
preprocessors, best_models, backbone, img_preprocess = load_artifacts()

if "pasted_text" not in st.session_state:
    st.session_state["pasted_text"] = ""
if "text_analyzed" not in st.session_state:
    st.session_state["text_analyzed"] = False

# Sidebar thu gon mac dinh de danh tron khong gian cho 2 cot kieu GPTZero
with st.sidebar:
    st.markdown("**Cấu hình 4 mô hình đang chạy (Offline CPU)**")
    st.markdown(
        "- **Task 1 (`% AI`):** Ridge (`alpha=0.1`)\n"
        "- **Task 2 (4 nhãn):** LinearSVC MultiOutput\n"
        "- **Task 3 (Cảnh báo):** LinearSVC (`C=0.1`)\n"
        "- **Task 4 (Cụm):** PCA(3) + K-Means++ (`k=3`)\n"
        "- **Ảnh:** MobileNetV2 (`[mean, std]`) + PCA(64)"
    )
    st.divider()
    enable_highlight = st.checkbox("Bật tô màu câu nghi vấn", value=True)
    st.caption(
        f"Quy ước: tự động bỏ ảnh/logo nhỏ hơn {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px "
        "và chỉ giữ ảnh trong /word/media/ đối với file .docx."
    )

st.markdown(
    "<div class='topbar'>"
    "<div class='brand-wrap'>"
    "<span class='brand-name'>AI Detector</span>"
    "<span class='brand-tag'>Sàng lọc báo cáo đa phương thức (Văn bản tiếng Việt + Hình ảnh)</span>"
    "</div>"
    "<span class='topbar-pill'>Human-in-the-loop · Offline CPU</span>"
    "</div>",
    unsafe_allow_html=True,
)

# Bo cuc 2 cot kieu GPTZero: Trai = Tai lieu & Highlight | Phai = Bang phan tich & Ket luan
col_left, col_right = st.columns([1.55, 1.0], gap="large")

raw_text = ""
valid_images = []
skipped_small = 0
source_name = ""
parse_s = 0.0
ready_to_run = False

with col_left:
    tab_file, tab_text = st.tabs(["Tải file báo cáo (.docx / .pdf)", "Nhập văn bản trực tiếp"])

    with tab_file:
        uploaded = st.file_uploader(
            "Kéo thả hoặc chọn file báo cáo (.docx, .pdf)",
            type=["docx", "pdf"],
            label_visibility="collapsed",
        )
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

    with tab_text:
        s_col1, s_col2, s_col3 = st.columns([1.15, 1.25, 1.1])
        if s_col1.button("Mẫu: Bài tự viết", width="stretch"):
            st.session_state["pasted_text"] = DEMO_SAMPLE_HUMAN
            st.session_state["text_analyzed"] = True
        if s_col2.button("Mẫu: Bài nghi AI", width="stretch"):
            st.session_state["pasted_text"] = DEMO_SAMPLE_AI_MIX
            st.session_state["text_analyzed"] = True
        if s_col3.button("Xóa nội dung", width="stretch"):
            st.session_state["pasted_text"] = ""
            st.session_state["text_analyzed"] = False

        pasted = st.text_area(
            "Nội dung báo cáo tiếng Việt",
            key="pasted_text",
            height=175,
            label_visibility="collapsed",
            placeholder="Dán nội dung báo cáo tiếng Việt vào đây hoặc chọn 1 mẫu phía trên rồi bấm Quét văn bản...",
        )
        if st.button("Quét văn bản", type="primary"):
            st.session_state["text_analyzed"] = bool(pasted.strip())
            if not pasted.strip():
                st.warning("Vui lòng nhập nội dung tiếng Việt trước khi quét.")

        if not ready_to_run and st.session_state["text_analyzed"] and pasted.strip():
            raw_text = pasted.strip()
            valid_images = []
            skipped_small = 0
            source_name = "Văn bản nhập trực tiếp"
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

    # ---------------- COT TRAI: VAN BAN HIGHLIGHT + ANH TRICH XUAT ----------------
    with col_left:
        img_tag = f" · {len(valid_images)} ảnh" if has_image == 1 else " · 0 ảnh"
        st.markdown(
            "<div class='gz-card'>"
            "<div class='gz-doc-header'>"
            f"<span class='gz-doc-title'>{html.escape(source_name)}</span>"
            f"<span class='gz-doc-meta'>{n_words} từ · {n_total} câu{img_tag} · {(parse_s + infer_s):.2f}s CPU</span>"
            "</div>"
            "<div class='gz-legend'>"
            f"<span><span class='gz-dot' style='background:#EA580C;'></span>Nghi vấn cao ({n_high})</span>"
            f"<span><span class='gz-dot' style='background:#F59E0B;'></span>Nghi vấn vừa ({n_mid})</span>"
            f"<span><span class='gz-dot' style='background:#E5E7EB;'></span>Ít dấu hiệu ({n_low})</span>"
            "<span style='color:#9CA3AF;'>Di chuột lên câu tô màu để xem lý do</span>"
            "</div>"
            + reader_html
            + "</div>",
            unsafe_allow_html=True,
        )

        if has_image == 1:
            filter_note = (
                f" (đã lọc {skipped_small} icon < {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px)"
                if skipped_small > 0
                else ""
            )
            st.markdown(
                f"<div class='section-label' style='margin-top:0.2rem;'>"
                f"Hình ảnh trích xuất từ báo cáo — {len(valid_images)} ảnh hợp lệ{filter_note}"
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

    # ---------------- COT PHAI: BANG PHAN TICH KIEU GPTZERO ----------------
    with col_right:
        alert_title, alert_color, alert_desc = ALERT_META[result["alert_level"]]
        overall_pct = result["pct_ai_overall"]
        text_pct = result["pct_ai_text"]
        donut_svg = build_donut_svg(overall_pct, pct_color(overall_pct))

        # Thanh 3 doan phan bo cau
        denom = max(n_total, 1)
        p_hi = n_high / denom * 100.0
        p_mi = n_mid / denom * 100.0
        p_lo = max(0.0, 100.0 - p_hi - p_mi)

        if has_image == 1:
            img_pct = result["pct_ai_image"]
            img_branch_html = (
                "<div class='branch-row'>"
                f"<div class='branch-top'><span class='branch-name'>Nhánh hình ảnh ({len(valid_images)} ảnh)</span>"
                f"<span class='branch-val'>{img_pct:.1f}%</span></div>"
                f"<div class='bar-track'><div class='bar-fill' style='width:{img_pct:.1f}%;background:{pct_color(img_pct)};'></div></div>"
                "</div>"
            )
        else:
            img_branch_html = (
                "<div class='branch-row'>"
                "<div class='branch-top'><span class='branch-name'>Nhánh hình ảnh</span>"
                "<span class='branch-val-na'>Không có ảnh (N/A)</span></div>"
                "<div class='bar-track'><div class='bar-fill' style='width:0%;'></div></div>"
                "</div>"
            )

        # Badges Task 2 & Cum Task 4
        badges = []
        for key in config.TASK2_LABELS:
            label_vi, tone = TASK2_DISPLAY[key]
            active = result["task2_flags"][key] == 1
            if active:
                cls = "badge-on-ok" if tone == "ok" else "badge-on-warn"
                prefix = "CÓ · "
            else:
                cls = "badge-off"
                prefix = "KHÔNG · "
            badges.append(f"<span class='badge {cls}'>{prefix}{label_vi}</span>")

        cl_title, cl_desc = CLUSTER_PROFILES[result["cluster_id"]]

        st.markdown(
            "<div class='gz-card'>"
            "<div class='verdict-row'>"
            + donut_svg
            + "<div>"
            "<div class='verdict-kicker'>Kết luận sàng lọc (Task 3)</div>"
            f"<div class='verdict-headline' style='color:{alert_color};'>{alert_title}</div>"
            f"<div class='verdict-desc'>{alert_desc}</div>"
            "</div>"
            "</div>"
            "<div class='section-label'>Ước lượng đa phương thức (Task 1)</div>"
            "<div class='branch-row'>"
            f"<div class='branch-top'><span class='branch-name'>Nhánh văn bản tiếng Việt</span>"
            f"<span class='branch-val'>{text_pct:.1f}%</span></div>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{text_pct:.1f}%;background:{pct_color(text_pct)};'></div></div>"
            "</div>"
            + img_branch_html
            + "<div class='section-label'>Tỷ lệ câu đánh dấu trong bài</div>"
            "<div class='seg-track'>"
            f"<div style='width:{p_hi:.1f}%;background:#EA580C;'></div>"
            f"<div style='width:{p_mi:.1f}%;background:#F59E0B;'></div>"
            f"<div style='width:{p_lo:.1f}%;background:#E5E7EB;'></div>"
            "</div>"
            "<div class='seg-caption'>"
            f"<span>Cao: {n_high}/{n_total}</span>"
            f"<span>Vừa: {n_mid}/{n_total}</span>"
            f"<span>Bình thường: {n_low}/{n_total}</span>"
            "</div>"
            "<div class='section-label'>Phân loại đa nhãn (Task 2)</div>"
            "<div class='badge-row'>" + "".join(badges) + "</div>"
            "<div class='section-label'>Cụm phong cách (Task 4)</div>"
            f"<div style='font-size:0.86rem;font-weight:700;color:#1F2937;'>{cl_title}</div>"
            f"<div style='font-size:0.8rem;color:#6B7280;margin-top:0.15rem;'>{cl_desc}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        # 3 tab gon gang ngay trong bang ket qua ben phai kieu GPTZero
        rtab_top, rtab_why, rtab_ask = st.tabs(["Câu nổi bật", "Lý do & Chỉ số", "Gợi ý vấn đáp"])

        with rtab_top:
            if scored_items:
                cards = []
                for sc, level, sent_txt, sent_reasons in scored_items[:5]:
                    border_c = "#EA580C" if level == "high" else "#F59E0B"
                    lvl_txt = "Nghi vấn cao" if level == "high" else "Nghi vấn vừa"
                    short_q = sent_txt if len(sent_txt) <= 175 else sent_txt[:172] + "..."
                    reason_str = "; ".join(sent_reasons)
                    cards.append(
                        f"<div class='top-sent-card' style='border-left-color:{border_c};'>"
                        f"<div class='top-sent-quote'>\"{html.escape(short_q)}\"</div>"
                        f"<div class='top-sent-meta'>"
                        f"<span><strong>{lvl_txt} ({sc:.2f})</strong></span>"
                        f"<span>{html.escape(reason_str)}</span>"
                        f"</div></div>"
                    )
                st.markdown("".join(cards), unsafe_allow_html=True)
            else:
                st.markdown(
                    "<div class='gz-card' style='font-size:0.86rem;color:#4B5563;'>"
                    "Không có câu nào vượt ngưỡng nghi vấn (&ge; 0.35). Cấu trúc câu trong bài khá tự nhiên."
                    "</div>",
                    unsafe_allow_html=True,
                )

        with rtab_why:
            reason_items = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
            st.markdown(
                "<div class='gz-card'>"
                "<div class='section-label' style='margin-top:0;'>Tín hiệu phát hiện</div>"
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
                "<div class='gz-card'>"
                "<div class='section-label' style='margin-top:0;'>Câu hỏi trao đổi nhanh với sinh viên</div>"
                f"{q_items}"
                "<div class='disclaimer-bar'>"
                "<strong>Lưu ý Human-in-the-loop:</strong> Kết quả chỉ mang tính chất sàng lọc hỗ trợ giảng viên, "
                "không sử dụng để tự động kết luận hay kỷ luật sinh viên."
                "</div></div>",
                unsafe_allow_html=True,
            )
else:
    with col_left:
        st.markdown(
            "<div class='gz-card' style='color:#4B5563;font-size:0.92rem;line-height:1.65;'>"
            "<div style='font-weight:700;color:#111827;margin-bottom:0.35rem;'>Sẵn sàng phân tích bài nộp</div>"
            "Chọn file báo cáo <strong>.docx</strong> hoặc <strong>.pdf</strong> ở khung trên, hoặc chuyển sang tab "
            "<strong>Nhập văn bản trực tiếp</strong> để thử ngay với 2 đoạn mẫu có sẵn."
            "</div>",
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            "<div class='gz-card'>"
            "<div class='verdict-kicker'>Quy trình kiểm tra 4 tác vụ</div>"
            "<ul class='reason-list' style='margin-top:0.5rem;'>"
            "<li><strong>Task 1:</strong> Ước lượng % AI văn bản &amp; hình ảnh (Ridge).</li>"
            "<li><strong>Task 2:</strong> Gắn 4 nhãn nghi vấn đa chiều (LinearSVC).</li>"
            "<li><strong>Task 3:</strong> Phân mức cảnh báo Thấp / Trung bình / Cao.</li>"
            "<li><strong>Task 4:</strong> Gán cụm phong cách viết (PCA + K-Means++).</li>"
            "<li><strong>Highlight mức câu:</strong> Đánh dấu câu nghi vấn &amp; gợi ý câu hỏi vấn đáp.</li>"
            "</ul>"
            "<div class='disclaimer-bar'>"
            "Chạy hoàn toàn cục bộ trên CPU với 9 file mô hình và trọng số MobileNetV2 đã cache."
            "</div></div>",
            unsafe_allow_html=True,
        )
