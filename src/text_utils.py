import re
import numpy as np

# 8 đặc trưng thống kê hành văn tiếng Việt (dùng chung cho 02a và app.py)
TEXT_STAT_NAMES = [
    "burstiness",
    "cv_sentence_len",
    "ttr",
    "avg_word_len",
    "avg_sent_len",
    "ai_connector_density",
    "punct_ratio",
    "hapax_ratio",
]

# Các cụm từ nối / khuôn mẫu văn phong AI tiếng Việt hay dùng
VI_AI_CONNECTORS = [
    "tóm lại",
    "nhìn chung",
    "bên cạnh đó",
    "hơn nữa",
    "ngoài ra",
    "điều này cho thấy",
    "không thể phủ nhận",
    "đóng vai trò quan trọng",
    "một cách hiệu quả",
    "từ đó giúp",
    "kết quả là",
    "trên thực tế",
    "đặc biệt là",
    "tuy nhiên",
    "do đó",
    "vì vậy",
    "trong khi đó",
    "đồng thời",
    "không chỉ",
    "mà còn",
    "đáng chú ý",
    "có thể thấy",
    "như vậy",
    "theo thống kê",
    "nhấn mạnh rằng",
]

_ABBR_PATTERN = re.compile(
    r"\b(TP|ThS|TS|PGS|GS|Mr|Mrs|Ms|Dr|St|No|v\.v|etc)\.",
    re.IGNORECASE,
)
_WORD_PATTERN = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿĀ-ỹ]+")
_PUNCT_PATTERN = re.compile(r"[.,;:!?–\-]")


def normalize_text(text):
    # Chuẩn hóa xuống dòng về khoảng trắng để app.py khớp phân phối tập train
    return re.sub(r"\s+", " ", str(text)).strip()


def split_sentences_vi(text):
    clean = normalize_text(text)
    if not clean:
        return []

    # Tạm thay dấu chấm trong chữ viết tắt, số thập phân và dấu ba chấm để không cắt nhầm câu
    protected = clean.replace("...", "<ELLIPSIS>")
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    protected = _ABBR_PATTERN.sub(lambda m: m.group(1) + "<DOT>", protected)

    parts = re.split(r"(?<=[.!?])\s+", protected)
    sentences = []
    for p in parts:
        s = p.replace("<DOT>", ".").replace("<ELLIPSIS>", "...").strip()
        if s:
            sentences.append(s)
    return sentences


def extract_text_stats(text):
    clean = normalize_text(text)
    if not clean:
        return np.zeros(len(TEXT_STAT_NAMES), dtype=np.float32)

    sentences = split_sentences_vi(clean)
    words = _WORD_PATTERN.findall(clean.lower())
    n_words = len(words)
    if n_words == 0:
        return np.zeros(len(TEXT_STAT_NAMES), dtype=np.float32)

    sent_lens = [len(_WORD_PATTERN.findall(s)) for s in sentences]
    sent_lens = [n for n in sent_lens if n > 0] or [n_words]

    mean_sent_len = float(np.mean(sent_lens))
    burstiness = float(np.std(sent_lens))
    cv_sent_len = burstiness / (mean_sent_len + 1e-6)

    word_counts = {}
    for w in words:
        word_counts[w] = word_counts.get(w, 0) + 1

    ttr = len(word_counts) / n_words
    hapax_count = sum(1 for c in word_counts.values() if c == 1)
    hapax_ratio = hapax_count / n_words
    avg_word_len = float(np.mean([len(w) for w in words]))

    lower_text = clean.lower()
    connector_hits = sum(lower_text.count(phrase) for phrase in VI_AI_CONNECTORS)
    ai_connector_density = connector_hits / (n_words + 1e-6)

    punct_count = len(_PUNCT_PATTERN.findall(clean))
    punct_ratio = punct_count / max(len(clean), 1)

    return np.array(
        [
            burstiness,
            cv_sent_len,
            ttr,
            avg_word_len,
            mean_sent_len,
            ai_connector_density,
            punct_ratio,
            hapax_ratio,
        ],
        dtype=np.float32,
    )


def score_sentence_suspicion(sentence, mean_len):
    # Tính điểm nghi ngờ [0, 1] cho từng câu để highlight kiểu GPTZero trên app.py
    lower_s = sentence.lower()
    words = _WORD_PATTERN.findall(lower_s)
    n_words = len(words)
    if n_words < 5:
        return 0.0, []

    reasons = []
    score = 0.0

    matched = [p for p in VI_AI_CONNECTORS if p in lower_s]
    if matched:
        score += min(0.55, 0.25 * len(matched))
        reasons.append("chứa cụm nối AI: " + ", ".join(matched[:2]))

    # Câu có độ dài sát mức trung bình và khá dài thường gặp trong văn bản AI đều đều
    if mean_len > 0 and n_words >= 15 and abs(n_words - mean_len) / mean_len <= 0.18:
        score += 0.25
        reasons.append("độ dài câu rất đều so với trung bình bài")

    comma_count = sentence.count(",")
    if comma_count >= 3:
        score += 0.20
        reasons.append(f"câu ghép nhiều dấu phẩy ({comma_count})")

    return min(1.0, round(score, 2)), reasons
