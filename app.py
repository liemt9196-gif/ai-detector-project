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
# Cau hinh trang & giao dien toi gian kieu cong cu hoc thuat
# ==============================================================================
st.set_page_config(
    page_title="Sàng lọc nội dung AI — Báo cáo học thuật",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* An nut Deploy mac dinh cua Streamlit de giao dien gon gang khi trinh chieu */
[data-testid="stAppDeployButton"], .stDeployButton { display: none !important; }

/* Nen tong the sang diu, tap trung vao noi dung bao cao */
[data-testid="stHeader"] { background: rgba(248, 250, 252, 0.92) !important; }
[data-testid="stAppViewContainer"] { background-color: #F8FAFC; }
[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
.block-container { padding-top: 3.6rem; padding-bottom: 2.5rem; max-width: 1200px; }

.page-header {
    padding-bottom: 0.85rem;
    margin-bottom: 1.1rem;
    border-bottom: 1px solid #E2E8F0;
}
.page-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.25rem 0;
    letter-spacing: -0.01em;
}
.page-subtitle {
    font-size: 0.93rem;
    color: #475569;
    margin: 0;
}

.section-heading {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.6rem 0;
    letter-spacing: -0.005em;
}

/* Thanh canh bao Task 3 */
.alert-banner {
    padding: 0.95rem 1.15rem;
    border-radius: 8px;
    border: 1px solid;
    border-left-width: 5px;
    margin: 0.75rem 0 1rem 0;
    font-size: 0.93rem;
    line-height: 1.5;
}
.alert-low { background-color: #F0FDF4; border-color: #BBF7D0; border-left-color: #0F766E; color: #115E59; }
.alert-mid { background-color: #FFFBEB; border-color: #FDE68A; border-left-color: #B45309; color: #78350F; }
.alert-high { background-color: #FEF2F2; border-color: #FECACA; border-left-color: #B91C1C; color: #7F1D1D; }
.alert-title { font-size: 1rem; font-weight: 700; margin-bottom: 0.2rem; }

/* Luoi 4 the KPI kem thanh tien do mau tinh te */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.15rem;
}
@media (max-width: 920px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.9rem 1rem;
}
.kpi-label {
    font-size: 0.8rem;
    color: #64748B;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}
.kpi-value-na {
    font-size: 1.05rem;
    font-weight: 700;
    color: #475569;
    line-height: 1.35;
    padding: 0.25rem 0 0.15rem 0;
}
.kpi-bar-track {
    width: 100%;
    height: 5px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.45rem 0 0.35rem 0;
}
.kpi-bar-fill { height: 100%; border-radius: 999px; }
.kpi-sub { font-size: 0.8rem; color: #64748B; margin-top: 0.2rem; }

/* The noi dung trang phang */
.panel-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
}
.panel-card-muted {
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
}

/* Nhan Task 2 */
.badge-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.35rem; }
.badge {
    display: inline-flex;
    align-items: center;
    padding: 0.3rem 0.72rem;
    border-radius: 6px;
    font-size: 0.84rem;
    font-weight: 600;
    border: 1px solid;
}
.badge-on-warn { background: #FEF2F2; color: #991B1B; border-color: #FECACA; }
.badge-on-ok { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
.badge-off { background: #F8FAFC; color: #64748B; border-color: #E2E8F0; }

/* Khung doc van ban highlight kieu GPTZero */
.hl-legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.65rem;
    font-size: 0.82rem;
    color: #475569;
    margin-bottom: 0.65rem;
}
.hl-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 1.15rem 1.3rem;
    line-height: 1.85;
    font-size: 0.95rem;
    color: #1E293B;
    max-height: 490px;
    overflow-y: auto;
}
.hl-box p { margin: 0 0 0.85rem 0; }
.hl-box p:last-child { margin-bottom: 0; }
.hl-high {
    background-color: #FEE2E2;
    border-bottom: 2px solid #DC2626;
    padding: 1px 3px;
    border-radius: 2px;
}
.hl-mid {
    background-color: #FEF3C7;
    border-bottom: 2px solid #D97706;
    padding: 1px 3px;
    border-radius: 2px;
}

/* Danh sach ly do & cau hoi van dap */
.reason-list { margin: 0; padding-left: 1.15rem; color: #334155; font-size: 0.9rem; line-height: 1.6; }
.reason-list li { margin-bottom: 0.45rem; }
.reason-list li:last-child { margin-bottom: 0; }

.q-item {
    display: flex;
    gap: 0.65rem;
    align-items: flex-start;
    margin-bottom: 0.65rem;
    font-size: 0.9rem;
    color: #1E293B;
    line-height: 1.55;
}
.q-item:last-child { margin-bottom: 0; }
.q-num {
    flex-shrink: 0;
    width: 22px;
    height: 22px;
    border-radius: 999px;
    background: #1E3A5F;
    color: #FFFFFF;
    font-size: 0.76rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
}

/* Sidebar note box */
.sidebar-note {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #1E3A5F;
    border-radius: 6px;
    padding: 0.75rem 0.85rem;
    font-size: 0.86rem;
    color: #334155;
    line-height: 1.5;
    margin-bottom: 0.9rem;
}
.sidebar-list {
    font-size: 0.85rem;
    color: #334155;
    line-height: 1.65;
    padding-left: 1.1rem;
    margin: 0.35rem 0 0 0;
}

/* Khung anh xem truoc dong deu chieu cao */
[data-testid="stImage"] img {
    height: 155px;
    width: 100%;
    object-fit: contain;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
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
        "Mức cảnh báo Thấp",
        "alert-low",
        "Ít tín hiệu bất thường (phân loại trực tiếp bởi LinearSVC — Task 3). Giảng viên có thể chấm bình thường và chỉ trao đổi thêm nếu cần.",
    ),
    1: (
        "Mức cảnh báo Trung bình",
        "alert-mid",
        "Có dấu hiệu pha trộn nội dung sinh tự động hoặc biên tập lại (phân loại trực tiếp bởi LinearSVC — Task 3). Nên rà soát các câu đánh dấu màu và hỏi vấn đáp ngắn.",
    ),
    2: (
        "Mức cảnh báo Cao",
        "alert-high",
        "Nhiều tín hiệu nghi vấn AI ở mức cao (phân loại trực tiếp bởi LinearSVC — Task 3). Khuyến nghị đối chiếu các đoạn tô đậm và trao đổi trực tiếp với sinh viên.",
    ),
}

# Ho so 3 cum thu duoc tu 03_3_kmeans_plus_plus.ipynb (da kiem chung tren train/val/test)
CLUSTER_PROFILES = {
    0: (
        "Cụm 0 — Nhóm văn phong nghi vấn AI cao",
        "Mật độ cấu trúc câu đồng đều cao, tỷ lệ văn bản AI trung bình khoảng 63% trên tập huấn luyện.",
    ),
    1: (
        "Cụm 1 — Nhóm văn phong thiên về tự viết",
        "Độ biến thiên câu tự nhiên hơn, tỷ lệ văn bản AI trung bình thấp nhất (~36% trên tập huấn luyện).",
    ),
    2: (
        "Cụm 2 — Nhóm văn phong trung gian / pha trộn",
        "Nằm ở vùng chuyển tiếp giữa văn viết tay và văn bản AI (~50% trên tập huấn luyện).",
    ),
}

STAT_LABELS_VI = {
    "burstiness": "Burstiness (độ lệch chuẩn độ dài câu)",
    "cv_sentence_len": "Hệ số biến thiên độ dài câu (CV)",
    "ttr": "Đa dạng từ vựng (TTR)",
    "avg_word_len": "Độ dài từ trung bình (ký tự)",
    "avg_sent_len": "Độ dài câu trung bình (từ)",
    "ai_connector_density": "Mật độ từ nối khuôn mẫu AI",
    "punct_ratio": "Tỷ lệ dấu câu",
    "hapax_ratio": "Tỷ lệ từ xuất hiện đúng 1 lần (Hapax)",
}

# Hai doan mau co san de giang vien/nhom thu nhanh khi bao ve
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
# 1. Nap 1 lan toan bo preprocessor, 4 model vo dich va MobileNetV2 (CPU)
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


def pct_bar_color(pct):
    if pct < 20.0:
        return "#0F766E"
    if pct <= 60.0:
        return "#D97706"
    return "#DC2626"


# ==============================================================================
# 4. Highlight cau nghi van kieu GPTZero, Ly do nghi ngo & Cau hoi van dap
# ==============================================================================
def build_highlighted_html(raw_text, mean_sent_len):
    paragraphs = [p.strip() for p in raw_text.splitlines() if p.strip()]
    if not paragraphs:
        return "<div class='hl-box'>Không tìm thấy văn bản để phân tích.</div>", 0, 0, 0

    html_paragraphs = []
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
                tip = html.escape(f"Điểm nghi vấn {score:.2f}: " + "; ".join(reasons))
                rendered_sents.append(f"<span class='hl-high' title='{tip}'>{safe_s}</span>")
            elif score >= 0.35:
                n_mid += 1
                tip = html.escape(f"Điểm nghi vấn {score:.2f}: " + "; ".join(reasons))
                rendered_sents.append(f"<span class='hl-mid' title='{tip}'>{safe_s}</span>")
            else:
                rendered_sents.append(safe_s)
        html_paragraphs.append("<p>" + " ".join(rendered_sents) + "</p>")

    box_html = "<div class='hl-box'>" + "".join(html_paragraphs) + "</div>"
    return box_html, n_total, n_mid, n_high


def build_suspicion_reasons(clean_text, raw_stats, result, has_image, n_images, skipped_small, n_mid, n_high):
    stat_map = dict(zip(TEXT_STAT_NAMES, raw_stats.tolist()))
    reasons = []

    lower_txt = clean_text.lower()
    matched_connectors = [p for p in VI_AI_CONNECTORS if p in lower_txt]
    if stat_map["ai_connector_density"] >= 0.015 or len(matched_connectors) >= 3:
        sample_c = ", ".join(f'"{c}"' for c in matched_connectors[:5])
        reasons.append(
            f"Mật độ cụm từ nối khuôn mẫu AI khá cao ({stat_map['ai_connector_density']:.3f}); "
            f"xuất hiện các cụm như: {sample_c}."
        )
    else:
        reasons.append(
            f"Mật độ cụm từ nối khuôn mẫu AI ở mức thấp ({stat_map['ai_connector_density']:.3f})."
        )

    if stat_map["cv_sentence_len"] < 0.35:
        reasons.append(
            f"Độ biến thiên độ dài câu thấp (Burstiness = {stat_map['burstiness']:.1f}, "
            f"CV = {stat_map['cv_sentence_len']:.2f}) — nhịp câu khá đều, thường gặp ở văn bản AI."
        )
    else:
        reasons.append(
            f"Độ biến thiên độ dài câu tự nhiên (Burstiness = {stat_map['burstiness']:.1f}, "
            f"CV = {stat_map['cv_sentence_len']:.2f})."
        )

    if stat_map["ttr"] < 0.38:
        reasons.append(
            f"Độ đa dạng từ vựng thấp (TTR = {stat_map['ttr']:.2f}, Hapax = {stat_map['hapax_ratio']:.2f}) "
            f"— lặp cấu trúc từ khá nhiều."
        )

    if n_high > 0 or n_mid > 0:
        reasons.append(
            f"Bộ quét mức câu đánh dấu {n_high} câu nghi vấn cao và {n_mid} câu nghi vấn vừa."
        )

    if has_image == 1:
        extra = f" (đã lọc bỏ {skipped_small} icon/logo < {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px)" if skipped_small else ""
        reasons.append(
            f"Phát hiện {n_images} hình ảnh hợp lệ{extra}; ước lượng nhánh ảnh đạt "
            f"{result['pct_ai_image']:.1f}% AI."
        )
    else:
        extra = f" sau khi lọc {skipped_small} icon/logo nhỏ" if skipped_small else ""
        reasons.append(
            f"Bài nộp không có hình ảnh hợp lệ{extra} — hệ thống chỉ chấm nhánh văn bản "
            f"và giữ tỷ lệ AI ảnh ở trạng thái Không có ảnh (N/A)."
        )

    return reasons


def generate_oral_questions(result, has_image):
    flags = result["task2_flags"]
    questions = []

    if flags["Co_van_ban_AI"] == 1:
        questions.append(
            "Em hãy tóm tắt lại bằng lời của mình luận điểm chính ở các đoạn được đánh dấu màu, "
            "và giải thích vì sao em chọn cách lập luận đó?"
        )
    if has_image == 1 and flags["Co_anh_AI"] == 1:
        questions.append(
            "Các hình minh họa / sơ đồ trong báo cáo do em tự vẽ bằng công cụ nào hay lấy từ nguồn nào? "
            "Em hãy giải thích ý nghĩa các thành phần chính trong hình."
        )
    if flags["Tron_lan_nguoi_AI"] == 1:
        questions.append(
            "Trong quá trình viết báo cáo, phần nào em tự triển khai và phần nào có tham khảo hoặc biên tập lại "
            "từ công cụ hỗ trợ? Em đã kiểm chứng số liệu thực tế như thế nào?"
        )
    if flags["Tu_lam_goc"] == 1 and not questions:
        questions.append(
            "Bài làm có nhiều dấu hiệu tự viết tốt. Em hãy chia sẻ khó khăn lớn nhất trong quá trình thực hiện "
            "và hướng cải tiến nếu có thêm thời gian?"
        )

    fallback = [
        "Nếu thay đổi giả thiết hoặc tập dữ liệu đầu vào ở phần phương pháp, kết quả báo cáo sẽ thay đổi như thế nào?",
        "Em hãy chỉ ra tài liệu tham khảo quan trọng nhất giúp em xây dựng nội dung chương này.",
    ]
    for q in fallback:
        if len(questions) >= 3:
            break
        if q not in questions:
            questions.append(q)

    return questions[:3]


# ==============================================================================
# 5. Giao dien chinh Streamlit
# ==============================================================================
preprocessors, best_models, backbone, img_preprocess = load_artifacts()

if "pasted_text" not in st.session_state:
    st.session_state["pasted_text"] = ""

with st.sidebar:
    st.markdown("<div class='section-heading'>Nguyên tắc sử dụng</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sidebar-note'>"
        "<strong>Hỗ trợ giảng viên (Human-in-the-loop):</strong> Hệ thống chỉ cung cấp tín hiệu sàng lọc ban đầu "
        "và câu hỏi gợi ý vấn đáp, <strong>không dùng để tự động kết tội</strong> sinh viên."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='section-heading'>Cấu hình mô hình (Offline CPU)</div>", unsafe_allow_html=True)
    st.markdown(
        "<ul class='sidebar-list'>"
        "<li><strong>Task 1 (% AI):</strong> Ridge (alpha=0.1)</li>"
        "<li><strong>Task 2 (4 nhãn):</strong> LinearSVC MultiOutput</li>"
        "<li><strong>Task 3 (Cảnh báo):</strong> LinearSVC (C=0.1)</li>"
        "<li><strong>Task 4 (Cụm):</strong> PCA(3) + K-Means++ (k=3)</li>"
        "<li><strong>Nhánh ảnh:</strong> MobileNetV2 [mean, std] + PCA(64)</li>"
        "</ul>",
        unsafe_allow_html=True,
    )

    st.divider()
    show_stats_table = st.checkbox("Hiển thị bảng 8 chỉ số hành văn chi tiết", value=False)
    st.caption(
        f"Bộ lọc ảnh rác: tự động bỏ qua icon/logo có rộng hoặc cao nhỏ hơn {config.MIN_IMG_SIZE} px "
        "và loại trừ ảnh trùng lặp."
    )

st.markdown(
    "<div class='page-header'>"
    "<div class='page-title'>Hệ thống sàng lọc nội dung AI trong báo cáo học thuật</div>"
    "<p class='page-subtitle'>Phân tích đa phương thức (Văn bản tiếng Việt + Hình ảnh) — "
    "ước lượng tỷ lệ AI, gắn 4 nhãn nghi vấn, phân mức cảnh báo và đánh dấu câu cần rà soát.</p>"
    "</div>",
    unsafe_allow_html=True,
)

tab_file, tab_text = st.tabs(["Tải file báo cáo (.docx / .pdf)", "Kiểm tra nhanh bằng văn bản"])

raw_text = ""
valid_images = []
skipped_small = 0
source_name = ""
parse_s = 0.0
ready_to_run = False

with tab_file:
    uploaded = st.file_uploader(
        "Chọn file báo cáo sinh viên (.docx hoặc .pdf)",
        type=["docx", "pdf"],
        help="Tự động tách văn bản tiếng Việt và ảnh nhúng, lọc icon/logo nhỏ hơn 64×64 px.",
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
    b_col1, b_col2, _ = st.columns([1.15, 1.35, 2.5])
    if b_col1.button("Điền mẫu: Bài tự viết", width="stretch"):
        st.session_state["pasted_text"] = DEMO_SAMPLE_HUMAN
    if b_col2.button("Điền mẫu: Bài nghi vấn AI", width="stretch"):
        st.session_state["pasted_text"] = DEMO_SAMPLE_AI_MIX

    pasted = st.text_area(
        "Nội dung văn bản tiếng Việt (không kèm ảnh)",
        key="pasted_text",
        height=165,
        placeholder="Dán đoạn báo cáo tiếng Việt vào đây hoặc chọn nhanh một mẫu ở trên rồi bấm Phân tích...",
    )
    if st.button("Phân tích văn bản", type="primary"):
        if pasted.strip():
            raw_text = pasted.strip()
            valid_images = []
            skipped_small = 0
            source_name = "Văn bản nhập trực tiếp"
            parse_s = 0.0
            ready_to_run = True
        else:
            st.warning("Vui lòng nhập hoặc chọn một đoạn văn bản tiếng Việt trước khi phân tích.")

if ready_to_run:
    if not raw_text.strip():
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

    # Thanh canh bao muc do (Task 3)
    alert_title, alert_css, alert_desc = ALERT_META[result["alert_level"]]
    st.markdown(
        f"<div class='alert-banner {alert_css}'>"
        f"<div class='alert-title'>{alert_title} &middot; {html.escape(source_name)}</div>"
        f"<div>{alert_desc}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # 4 the KPI kem thanh tien do mau tinh te
    n_words = len(clean_text.split())
    overall_pct = result["pct_ai_overall"]
    text_pct = result["pct_ai_text"]
    overall_bar = (
        f"<div class='kpi-bar-track'>"
        f"<div class='kpi-bar-fill' style='width:{overall_pct:.1f}%;background:{pct_bar_color(overall_pct)};'></div>"
        f"</div>"
    )
    text_bar = (
        f"<div class='kpi-bar-track'>"
        f"<div class='kpi-bar-fill' style='width:{text_pct:.1f}%;background:{pct_bar_color(text_pct)};'></div>"
        f"</div>"
    )

    if has_image == 1:
        img_pct = result["pct_ai_image"]
        img_body = (
            f"<div class='kpi-value'>{img_pct:.1f}%</div>"
            f"<div class='kpi-bar-track'>"
            f"<div class='kpi-bar-fill' style='width:{img_pct:.1f}%;background:{pct_bar_color(img_pct)};'></div>"
            f"</div>"
            f"<div class='kpi-sub'>{len(valid_images)} ảnh hợp lệ</div>"
        )
        overall_sub = "Trọng số 0.7 văn bản + 0.3 ảnh"
    else:
        img_body = (
            "<div class='kpi-value-na'>Không có ảnh (N/A)</div>"
            "<div class='kpi-bar-track'><div class='kpi-bar-fill' style='width:0%;'></div></div>"
            "<div class='kpi-sub'>Chỉ đánh giá nhánh văn bản</div>"
        )
        overall_sub = "Bằng % AI văn bản (0 ảnh)"

    kpi_html = (
        "<div class='kpi-grid'>"
        f"<div class='kpi-card'><div class='kpi-label'>Ước lượng % AI tổng thể</div>"
        f"<div class='kpi-value'>{overall_pct:.1f}%</div>{overall_bar}<div class='kpi-sub'>{overall_sub}</div></div>"
        f"<div class='kpi-card'><div class='kpi-label'>Ước lượng % AI văn bản</div>"
        f"<div class='kpi-value'>{text_pct:.1f}%</div>{text_bar}<div class='kpi-sub'>Mô hình Ridge (Task 1)</div></div>"
        f"<div class='kpi-card'><div class='kpi-label'>Ước lượng % AI hình ảnh</div>{img_body}</div>"
        f"<div class='kpi-card'><div class='kpi-label'>Thời gian xử lý (CPU)</div>"
        f"<div class='kpi-value'>{(parse_s + infer_s):.2f}s</div>"
        f"<div class='kpi-bar-track'><div class='kpi-bar-fill' style='width:100%;background:#1E3A5F;'></div></div>"
        f"<div class='kpi-sub'>{n_words} từ tiếng Việt</div></div>"
        "</div>"
    )
    st.markdown(kpi_html, unsafe_allow_html=True)

    # Hang Task 2 (4 the nhan) & Task 4 (Cum phong cach)
    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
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

        st.markdown(
            "<div class='panel-card'>"
            "<div class='section-heading'>Phân loại đa nhãn (Task 2)</div>"
            "<div class='badge-row'>" + "".join(badges) + "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    with c_right:
        cl_title, cl_desc = CLUSTER_PROFILES[result["cluster_id"]]
        st.markdown(
            "<div class='panel-card'>"
            "<div class='section-heading'>Cụm phong cách (Task 4)</div>"
            f"<div style='font-weight:600;color:#1E293B;font-size:0.92rem;margin-bottom:0.2rem;'>{cl_title}</div>"
            f"<div style='font-size:0.86rem;color:#475569;line-height:1.5;'>{cl_desc}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    # Khu vuc phan tich chi tiet: Highlight cau (trai) + Ly do & Cau hoi van dap (phai)
    mean_sent_len = float(raw_stats[TEXT_STAT_NAMES.index("avg_sent_len")])
    hl_html, n_total, n_mid, n_high = build_highlighted_html(raw_text, mean_sent_len)
    reasons = build_suspicion_reasons(
        clean_text, raw_stats, result, has_image, len(valid_images), skipped_small, n_mid, n_high
    )
    questions = generate_oral_questions(result, has_image)

    col_hl, col_explain = st.columns([1.45, 1.0])
    with col_hl:
        st.markdown(
            "<div class='section-heading'>Đánh dấu câu nghi vấn (tham khảo GPTZero)</div>"
            "<div class='hl-legend'>"
            f"<span><span class='hl-high'>Nghi vấn cao ({n_high})</span></span>"
            f"<span><span class='hl-mid'>Nghi vấn vừa ({n_mid})</span></span>"
            f"<span>Tổng số câu: <strong>{n_total}</strong></span>"
            "<span>(di chuột lên câu tô màu để xem lý do)</span>"
            "</div>"
            + hl_html,
            unsafe_allow_html=True,
        )

    with col_explain:
        reason_items = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
        st.markdown(
            "<div class='panel-card'>"
            "<div class='section-heading'>Lý do nghi ngờ &amp; tín hiệu phát hiện</div>"
            f"<ul class='reason-list'>{reason_items}</ul>"
            "</div>",
            unsafe_allow_html=True,
        )

        q_items = "".join(
            f"<div class='q-item'><span class='q-num'>{idx}</span><span>{html.escape(q)}</span></div>"
            for idx, q in enumerate(questions, start=1)
        )
        st.markdown(
            "<div class='panel-card-muted'>"
            "<div class='section-heading'>Gợi ý câu hỏi vấn đáp cho giảng viên</div>"
            f"{q_items}"
            "</div>",
            unsafe_allow_html=True,
        )

    if show_stats_table:
        st.markdown("<div class='section-heading' style='margin-top:0.5rem;'>Chi tiết 8 chỉ số hành văn tiếng Việt</div>", unsafe_allow_html=True)
        df_stats = pd.DataFrame({
            "Chỉ số": [STAT_LABELS_VI[k] for k in TEXT_STAT_NAMES],
            "Mã đặc trưng": TEXT_STAT_NAMES,
            "Giá trị": [round(float(v), 4) for v in raw_stats],
        })
        st.dataframe(df_stats, width="stretch", hide_index=True)

    # Xem truoc toi da 8 anh da tach tu bai nop
    if has_image == 1:
        header_txt = f"Hình ảnh trích xuất từ bài nộp ({len(valid_images)} ảnh hợp lệ"
        if skipped_small > 0:
            header_txt += f", đã lọc {skipped_small} icon/logo < {config.MIN_IMG_SIZE}×{config.MIN_IMG_SIZE} px"
        header_txt += ")"
        st.markdown(f"<div class='section-heading' style='margin-top:0.8rem;'>{header_txt}</div>", unsafe_allow_html=True)
        if len(valid_images) > 8:
            st.caption("Hiển thị xem trước 8 ảnh đầu tiên; mô hình đã tính đặc trưng trên toàn bộ ảnh hợp lệ.")

        preview_imgs = valid_images[:8]
        cols = st.columns(4)
        for idx, im in enumerate(preview_imgs):
            with cols[idx % 4]:
                st.image(im, caption=f"Ảnh {idx + 1} ({im.size[0]}×{im.size[1]} px)", width="stretch")
else:
    st.markdown(
        "<div class='panel-card' style='color:#475569;font-size:0.92rem;'>"
        "Tải lên file báo cáo <strong>.docx</strong> hoặc <strong>.pdf</strong> ở tab đầu tiên, "
        "hoặc chuyển sang tab <strong>Kiểm tra nhanh bằng văn bản</strong> để dùng thử ngay với 2 đoạn mẫu có sẵn. "
        "Toàn bộ 9 file mô hình và MobileNetV2 chạy hoàn toàn cục bộ trên CPU."
        "</div>",
        unsafe_allow_html=True,
    )
