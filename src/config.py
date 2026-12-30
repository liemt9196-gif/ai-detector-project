"""Shared configuration and interface contract for TV1, TV2, and TV3."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_TEXT_DIR = DATA_DIR / "raw" / "text"
RAW_IMAGE_DIR = DATA_DIR / "raw" / "images"
CACHE_DIR = DATA_DIR / "cache"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

# Reproducibility
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Multimodal fusion settings
TEXT_WEIGHT = 0.70
IMAGE_WEIGHT = 0.30
TFIDF_MAX_FEATURES = 3000
SVD_COMPONENTS = 64
PCA_COMPONENTS = 64
IMG_SIZE = 224
MIN_IMG_SIZE = 64

# Canonical label definitions & ClassifierChain order
TASK1_TARGETS = ["pct_ai_text", "pct_ai_image"]
TASK2_LABELS = [
    "Co_van_ban_AI",
    "Co_anh_AI",
    "Tu_lam_goc",
    "Tron_lan_nguoi_AI",
]
TASK3_TARGET = "alert_level"
TASK3_CLASSES = ["Thap", "Trung binh", "Cao"]  # <20%, 20-60%, >60%

# Saved preprocessor & best model paths (used by app.py)
PREPROCESSOR_PATHS = {
    "text_vectorizer": MODELS_DIR / "text_vectorizer.joblib",
    "text_svd": MODELS_DIR / "text_svd.joblib",
    "text_stat_scaler": MODELS_DIR / "text_stat_scaler.joblib",
    "image_pca": MODELS_DIR / "image_pca.joblib",
    "final_scaler": MODELS_DIR / "final_scaler.joblib",
}
BEST_MODEL_PATHS = {
    "task1": MODELS_DIR / "best_task1.joblib",
    "task2": MODELS_DIR / "best_task2.joblib",
    "task3": MODELS_DIR / "best_task3.joblib",
    "task4": MODELS_DIR / "best_task4.joblib",
}

# Cac mo hinh doi chieu bo sung de app.py chay truc tiep du ca 6 thuat toan
EXTRA_MODEL_PATHS = {
    "rf_task1": MODELS_DIR / "cand_tv1_task1_rf.joblib",
    "rf_task2": MODELS_DIR / "cand_tv1_task2_rf.joblib",
    "rf_task3": MODELS_DIR / "cand_tv1_task3_rf.joblib",
    "dt_task3": MODELS_DIR / "cand_tv1_task3_dt.joblib",
    "dbscan": MODELS_DIR / "dbscan_detector.joblib",
}
