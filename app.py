import html
import re
import unicodedata
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ==============================================================================
# COMPATIBILITY CLASS FOR PICKLED SCRATCH LINEAR REGRESSION ARTIFACTS
# ==============================================================================
class ScratchLinearRegression:
    """Fallback / compatible class so joblib can unpickle models saved in __main__."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iters: int = 1000,
        lr: float | None = None,
        epochs: int | None = None,
        fit_intercept: bool = True,
    ):
        self.learning_rate = float(lr if lr is not None else learning_rate)
        self.n_iters = int(epochs if epochs is not None else n_iters)
        self.fit_intercept = bool(fit_intercept)
        self.weights = None
        self.coef_ = None
        self.bias = 0.0
        self.intercept_ = 0.0

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        n_samples, n_features = X_arr.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        use_intercept = bool(getattr(self, "fit_intercept", True))
        step_lr = float(getattr(self, "learning_rate", 0.01))
        iters = max(1, int(getattr(self, "n_iters", 1000)))

        for _ in range(iters):
            y_pred = X_arr @ self.weights + (self.bias if use_intercept else 0.0)
            error = y_pred - y_arr
            dw = (X_arr.T @ error) / max(1, n_samples)
            self.weights -= step_lr * dw
            if use_intercept:
                db = float(np.mean(error))
                self.bias -= step_lr * db

        self.coef_ = self.weights
        self.intercept_ = self.bias
        return self

    def _get_weights_and_bias(self):
        if getattr(self, "coef_", None) is not None:
            w = np.asarray(self.coef_, dtype=float).reshape(-1)
        elif getattr(self, "weights", None) is not None:
            w = np.asarray(self.weights, dtype=float).reshape(-1)
        else:
            w = None

        if getattr(self, "intercept_", None) is not None:
            b = float(np.asarray(self.intercept_).reshape(-1)[0])
        elif getattr(self, "bias", None) is not None:
            b = float(np.asarray(self.bias).reshape(-1)[0])
        else:
            b = 0.0
        return w, b

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        w, b = self._get_weights_and_bias()
        if w is None:
            raise ValueError("ScratchLinearRegression has no trained weights loaded.")
        use_intercept = bool(getattr(self, "fit_intercept", True))
        return X_arr @ w + (b if use_intercept else 0.0)

    def get_params(self, deep: bool = True):
        return {
            "learning_rate": float(getattr(self, "learning_rate", 0.01)),
            "n_iters": int(getattr(self, "n_iters", 1000)),
            "fit_intercept": bool(getattr(self, "fit_intercept", True)),
        }

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


# ==============================================================================
# 1. PAGE CONFIGURATION & THEME STYLING
# ==============================================================================
st.set_page_config(
    page_title="MULTI-MODAL ML PLATFORM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Project root & exact artifact directories
PROJECT_ROOT = Path(r"D:\Uni_Bedo\Machine Learning\End-to-End-Multi-Modal-ML")
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else PROJECT_ROOT

IMAGE_MODEL_DIR = BASE_DIR / "Models_image" / "modelsssssssssss"
NUMERIC_MODEL_DIR = BASE_DIR / "Models_Numeric" / "saved_models"
SPAM_MODEL_DIR = BASE_DIR / "Model_Text" / "models"
ARABIC_MODEL_DIR = BASE_DIR / "Model_Text" / "models_arabic_sentiment"

CUSTOM_CSS = """
<style>
    :root {
        --bg-primary: #090d16;
        --bg-secondary: #111827;
        --bg-card: rgba(17, 24, 39, 0.85);
        --border-subtle: rgba(139, 92, 246, 0.24);
        --border-hover: rgba(59, 130, 246, 0.55);
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --accent-blue: #3b82f6;
        --accent-violet: #8b5cf6;
        --accent-emerald: #10b981;
        --accent-rose: #f43f5e;
        --accent-amber: #f59e0b;
    }

    .stApp {
        background: radial-gradient(circle at 15% 10%, rgba(139, 92, 246, 0.14), transparent 36%),
                    radial-gradient(circle at 85% 15%, rgba(59, 130, 246, 0.14), transparent 38%),
                    linear-gradient(180deg, #070b13 0%, #0d1322 100%);
        color: var(--text-primary);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b101d 0%, #11182c 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    .hero-banner {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.92) 55%, rgba(49, 46, 129, 0.35) 100%);
        border: 1px solid rgba(139, 92, 246, 0.32);
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.42);
    }

    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        background: linear-gradient(90deg, #e2e8f0 0%, #93c5fd 45%, #c4b5fd 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 8px 0;
    }

    .hero-subtitle {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin: 0;
    }

    .section-header {
        background: rgba(15, 23, 42, 0.72);
        border-left: 4px solid var(--accent-violet);
        border-radius: 10px;
        padding: 14px 20px;
        margin-bottom: 20px;
    }

    .dash-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 22px;
        min-height: 215px;
        min-width: 0;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
    }

    .dash-card:hover {
        transform: translateY(-3px);
        border-color: var(--border-hover);
        box-shadow: 0 14px 32px rgba(59, 130, 246, 0.16);
    }

    .card-badge {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        padding: 4px 10px;
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.18);
        color: #a5b4fc;
        border: 1px solid rgba(129, 140, 248, 0.35);
        margin-bottom: 12px;
    }

    .card-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0 0 8px 0;
    }

    .card-desc {
        font-size: 0.92rem;
        color: var(--text-secondary);
        line-height: 1.5;
        margin: 0;
    }

    .result-card {
        background: linear-gradient(160deg, rgba(17, 24, 39, 0.94) 0%, rgba(15, 23, 42, 0.88) 100%);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
        min-width: 0;
        overflow: hidden;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }

    .result-model-name {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #93c5fd;
        margin-bottom: 6px;
        overflow-wrap: anywhere;
    }

    .result-value {
        font-size: clamp(1.1rem, 1.5vw, 1.45rem);
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 6px;
        overflow-wrap: anywhere;
        line-height: 1.25;
    }

    .result-meta {
        font-size: 0.85rem;
        color: #94a3b8;
        overflow-wrap: anywhere;
    }

    .pill-positive {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        background: rgba(16, 185, 129, 0.18);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }

    .pill-negative {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        background: rgba(244, 63, 94, 0.18);
        color: #fda4af;
        border: 1px solid rgba(244, 63, 94, 0.45);
    }

    .pill-neutral {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        background: rgba(139, 92, 246, 0.18);
        color: #ddd6fe;
        border: 1px solid rgba(139, 92, 246, 0.45);
    }

    .rtl-box {
        direction: rtl;
        text-align: right;
        font-family: "Segoe UI", Tahoma, Arial, sans-serif;
    }

    .info-callout {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 12px;
        padding: 14px 18px;
        color: #cbd5e1;
        font-size: 0.92rem;
        margin-top: 10px;
        overflow-wrap: anywhere;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"


def navigate_to(page_name: str):
    st.session_state.active_page = page_name


# ==============================================================================
# 2. MODEL LOADING WITH CACHING & EXPLICIT ERROR REPORTING
# ==============================================================================
def _safe_load_joblib(path: Path, artifacts: dict, key: str):
    if not path.exists():
        artifacts["errors"].append(f"Missing file: `{path}`")
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        artifacts["errors"].append(f"Failed loading `{path.name}` ({path}): {type(exc).__name__}: {exc}")
        return None


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=-1, keepdims=True)


def _safe_predict_classifier(model, X):
    """Handles scikit-learn version mismatches such as missing 'multi_class' on older LogisticRegression pickles."""
    try:
        pred_idx = int(model.predict(X)[0])
        probs = None
        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(X)[0]
            except AttributeError as exc:
                if "multi_class" not in str(exc):
                    raise
                if hasattr(model, "decision_function"):
                    dec = np.asarray(model.decision_function(X), dtype=float)
                    if dec.ndim == 1:
                        p1 = 1.0 / (1.0 + np.exp(-dec[0]))
                        probs = np.array([1.0 - p1, p1], dtype=float)
                    else:
                        probs = _softmax(dec)[0]
        return pred_idx, probs
    except AttributeError as exc:
        if "multi_class" in str(exc) and hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            intercept = np.asarray(getattr(model, "intercept_", 0.0), dtype=float)
            scores = np.asarray(X, dtype=float) @ coef.T + intercept
            if scores.ndim == 1 or scores.shape[1] == 1:
                s = float(np.asarray(scores).reshape(-1)[0])
                p1 = 1.0 / (1.0 + np.exp(-s))
                probs = np.array([1.0 - p1, p1], dtype=float)
                classes = getattr(model, "classes_", [0, 1])
                pred_idx = int(classes[1 if p1 >= 0.5 else 0])
                return pred_idx, probs
            probs = _softmax(scores)[0]
            classes = getattr(model, "classes_", np.arange(len(probs)))
            pred_idx = int(classes[int(np.argmax(probs))])
            return pred_idx, probs
        raise


@st.cache_resource(show_spinner="Loading Flower Image Classification artifacts...")
def load_flower_artifacts():
    artifacts = {"errors": [], "bundle": None, "config": None}
    bundle = _safe_load_joblib(IMAGE_MODEL_DIR / "flower_models.joblib", artifacts, "bundle")
    cfg = _safe_load_joblib(IMAGE_MODEL_DIR / "config.joblib", artifacts, "config")

    if not isinstance(bundle, dict):
        bundle = {}

    if "scaler" not in bundle or bundle["scaler"] is None:
        bundle["scaler"] = _safe_load_joblib(IMAGE_MODEL_DIR / "scaler.joblib", artifacts, "scaler")
    if "pca" not in bundle or bundle["pca"] is None:
        bundle["pca"] = _safe_load_joblib(IMAGE_MODEL_DIR / "pca.joblib", artifacts, "pca")
    if "pca_knn" not in bundle or bundle["pca_knn"] is None:
        bundle["pca_knn"] = _safe_load_joblib(IMAGE_MODEL_DIR / "pca_knn.joblib", artifacts, "pca_knn")
    if "pca_km" not in bundle or bundle["pca_km"] is None:
        bundle["pca_km"] = _safe_load_joblib(IMAGE_MODEL_DIR / "pca_kmeans.joblib", artifacts, "pca_km")
    if "lr" not in bundle or bundle["lr"] is None:
        bundle["lr"] = _safe_load_joblib(IMAGE_MODEL_DIR / "logistic_regression_best.joblib", artifacts, "lr")
    if "knn" not in bundle or bundle["knn"] is None:
        bundle["knn"] = _safe_load_joblib(IMAGE_MODEL_DIR / "knn_best.joblib", artifacts, "knn")
    if "kmeans" not in bundle or bundle["kmeans"] is None:
        bundle["kmeans"] = _safe_load_joblib(IMAGE_MODEL_DIR / "kmeans_best.joblib", artifacts, "kmeans")

    merged_cfg = {}
    if isinstance(cfg, dict):
        merged_cfg.update(cfg)
    for k in ("display_names", "img_size", "cluster_to_label"):
        if k in bundle and bundle[k] is not None:
            merged_cfg[k] = bundle[k]

    if "display_names" not in merged_cfg:
        merged_cfg["display_names"] = ["sunflower", "passionflower", "petunia"]
    if "img_size" not in merged_cfg:
        merged_cfg["img_size"] = 64
    if "cluster_to_label" in merged_cfg and isinstance(merged_cfg["cluster_to_label"], dict):
        merged_cfg["cluster_to_label"] = {
            int(c): int(lbl) for c, lbl in merged_cfg["cluster_to_label"].items()
        }

    artifacts["bundle"] = bundle
    artifacts["config"] = merged_cfg
    return artifacts


@st.cache_resource(show_spinner="Loading Car Price Prediction models...")
def load_car_artifacts():
    artifacts = {"errors": [], "models": {}}
    model_specs = [
        ("lr_scratch", NUMERIC_MODEL_DIR / "lr_scratch_model.joblib"),
        ("lr_sklearn", NUMERIC_MODEL_DIR / "lr_sklearn_model.joblib"),
        ("knn_sklearn", NUMERIC_MODEL_DIR / "knn_sklearn_model.joblib"),
    ]
    for key, path in model_specs:
        loaded = _safe_load_joblib(path, artifacts, key)
        if loaded is not None:
            if key == "lr_scratch" and not isinstance(loaded, dict) and hasattr(loaded, "predict"):
                loaded = {"model": loaded, "model_name": "Linear Regression (From Scratch)"}
            artifacts["models"][key] = loaded
    return artifacts


@st.cache_resource(show_spinner="Loading English Spam Detection models...")
def load_spam_artifacts():
    artifacts = {"errors": [], "vectorizer": None, "svm": None, "lr": None}
    artifacts["vectorizer"] = _safe_load_joblib(
        SPAM_MODEL_DIR / "tfidf_vectorizer.joblib", artifacts, "vectorizer"
    )
    artifacts["svm"] = _safe_load_joblib(
        SPAM_MODEL_DIR / "linear_svm_best.joblib", artifacts, "svm"
    )
    artifacts["lr"] = _safe_load_joblib(
        SPAM_MODEL_DIR / "logistic_regression_best.joblib", artifacts, "lr"
    )
    return artifacts


@st.cache_resource(show_spinner="Loading Arabic Sentiment Analysis model...")
def load_arabic_artifacts():
    artifacts = {"errors": [], "vectorizer": None, "svm": None}
    artifacts["vectorizer"] = _safe_load_joblib(
        ARABIC_MODEL_DIR / "tfidf_vectorizer.joblib", artifacts, "vectorizer"
    )
    artifacts["svm"] = _safe_load_joblib(
        ARABIC_MODEL_DIR / "linear_svm.joblib", artifacts, "svm"
    )
    return artifacts


# ==============================================================================
# 3. PREPROCESSING & INFERENCE PIPELINES (MATCHING TRAINING NOTEBOOKS)
# ==============================================================================

# --- A. Flower Image Preprocessing & Inference ---
def _center_crop(img_float_rgb: np.ndarray) -> np.ndarray:
    h, w = img_float_rgb.shape[:2]
    return img_float_rgb[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]


def _hsv_hist(img_float_rgb: np.ndarray, bins: int = 16) -> np.ndarray:
    img_u8 = np.clip(img_float_rgb * 255.0, 0, 255).astype("uint8")
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV)
    ranges = [(0, 180), (0, 256), (0, 256)]
    h = np.concatenate(
        [np.histogram(hsv[:, :, i], bins=bins, range=ranges[i])[0] for i in range(3)]
    ).astype("float32")
    total = h.sum()
    return h / total if total > 0 else h


def _rgb_hist(img_float_rgb: np.ndarray, bins: int = 16) -> np.ndarray:
    h = np.concatenate(
        [np.histogram(img_float_rgb[:, :, i], bins=bins, range=(0.0, 1.0))[0] for i in range(3)]
    ).astype("float32")
    total = h.sum()
    return h / total if total > 0 else h


def extract_flower_features(pil_image: Image.Image, img_size: int = 64) -> np.ndarray:
    rgb_u8 = cv2.resize(np.array(pil_image.convert("RGB")), (img_size, img_size))
    img_norm = rgb_u8.astype("float32") / 255.0
    cropped = _center_crop(img_norm)
    feat = np.concatenate([_hsv_hist(cropped, bins=16), _rgb_hist(cropped, bins=16)])
    return feat.reshape(1, -1)


def predict_flower_all_models(pil_image: Image.Image, artifacts: dict) -> dict:
    bundle = artifacts["bundle"]
    cfg = artifacts["config"]
    img_size = int(cfg.get("img_size", 64))
    display_names = cfg.get("display_names", ["sunflower", "passionflower", "petunia"])
    cluster_to_label = cfg.get("cluster_to_label", {})

    raw_feat = extract_flower_features(pil_image, img_size=img_size)
    out = {
        "raw_shape": raw_feat.shape,
        "knn": None,
        "lr": None,
        "kmeans": None,
    }

    scaler = bundle.get("scaler")
    scaled_feat = scaler.transform(raw_feat) if scaler is not None else None

    # KNN (uses pca_knn -> knn)
    try:
        knn_model = bundle.get("knn")
        pca_knn = bundle.get("pca_knn")
        if knn_model is None:
            out["knn"] = {"status": "error", "message": "KNN model (`knn_best.joblib`) is unavailable."}
        elif scaled_feat is None:
            out["knn"] = {"status": "error", "message": "Scaler (`scaler.joblib`) is unavailable."}
        else:
            x_knn = pca_knn.transform(scaled_feat) if pca_knn is not None else scaled_feat
            pred_idx, p = _safe_predict_classifier(knn_model, x_knn)
            label = display_names[pred_idx] if pred_idx < len(display_names) else str(pred_idx)
            probs_dict = None
            conf_val = None
            if p is not None:
                classes = getattr(knn_model, "classes_", np.arange(len(p)))
                probs_dict = {
                    (display_names[int(c)] if int(c) < len(display_names) else str(c)): float(val)
                    for c, val in zip(classes, p)
                }
                conf_val = float(np.max(p))
            out["knn"] = {
                "status": "ok",
                "model_name": "K-Nearest Neighbors (KNN)",
                "label": label,
                "confidence": conf_val,
                "probs": probs_dict,
                "pca_dims": x_knn.shape[1],
            }
    except Exception as exc:
        out["knn"] = {"status": "error", "message": f"KNN inference error: {exc}"}

    # Logistic Regression (uses pca -> lr)
    try:
        lr_model = bundle.get("lr")
        pca_lr = bundle.get("pca")
        if lr_model is None:
            out["lr"] = {
                "status": "error",
                "message": "Logistic Regression model (`logistic_regression_best.joblib`) is unavailable.",
            }
        elif scaled_feat is None:
            out["lr"] = {"status": "error", "message": "Scaler (`scaler.joblib`) is unavailable."}
        else:
            x_lr = pca_lr.transform(scaled_feat) if pca_lr is not None else scaled_feat
            pred_idx, p = _safe_predict_classifier(lr_model, x_lr)
            label = display_names[pred_idx] if pred_idx < len(display_names) else str(pred_idx)
            probs_dict = None
            conf_val = None
            if p is not None:
                classes = getattr(lr_model, "classes_", np.arange(len(p)))
                probs_dict = {
                    (display_names[int(c)] if int(c) < len(display_names) else str(c)): float(val)
                    for c, val in zip(classes, p)
                }
                conf_val = float(np.max(p))
            out["lr"] = {
                "status": "ok",
                "model_name": "Logistic Regression",
                "label": label,
                "confidence": conf_val,
                "probs": probs_dict,
                "pca_dims": x_lr.shape[1],
            }
    except Exception as exc:
        out["lr"] = {"status": "error", "message": f"Logistic Regression inference error: {exc}"}

    # KMeans (unsupervised clustering on sqrt(raw_feat) -> pca_km -> kmeans)
    try:
        km_model = bundle.get("kmeans")
        pca_km = bundle.get("pca_km")
        if km_model is None:
            out["kmeans"] = {
                "status": "error",
                "message": "KMeans model (`kmeans_best.joblib`) is unavailable.",
            }
        else:
            sqrt_feat = np.sqrt(np.clip(raw_feat, 0.0, None))
            x_km = pca_km.transform(sqrt_feat) if pca_km is not None else sqrt_feat
            cluster_id = int(km_model.predict(x_km)[0])
            mapped_label = None
            if isinstance(cluster_to_label, dict) and cluster_id in cluster_to_label:
                lbl_idx = int(cluster_to_label[cluster_id])
                if 0 <= lbl_idx < len(display_names):
                    mapped_label = display_names[lbl_idx]
            out["kmeans"] = {
                "status": "ok",
                "model_name": "K-Means Clustering (Unsupervised)",
                "cluster": cluster_id,
                "mapped_label": mapped_label,
                "pca_dims": x_km.shape[1],
            }
    except Exception as exc:
        out["kmeans"] = {"status": "error", "message": f"KMeans inference error: {exc}"}

    return out


# --- B. Car Price Prediction Preprocessing & Inference ---
def _get_car_meta(car_artifacts: dict) -> dict:
    for b in car_artifacts["models"].values():
        if isinstance(b, dict) and isinstance(b.get("meta"), dict):
            return b["meta"]
    return {}


def preprocess_car_input(user_input: dict, meta: dict) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    max_year = int(meta.get("max_year", 2019))
    car_year = int(user_input["Year"])
    car_age = float((max_year + 1) - car_year)

    km_raw = float(user_input["Kilometers_Driven"])
    km_bounds = meta.get("km_bounds")
    if isinstance(km_bounds, (list, tuple)) and len(km_bounds) == 2:
        low_b, high_b = float(km_bounds[0]), float(km_bounds[1])
        km_clipped = float(np.clip(km_raw, low_b, high_b))
        if km_clipped != km_raw:
            notes.append(
                f"Kilometers_Driven clipped from {km_raw:,.0f} to training IQR bounds [{low_b:,.0f}, {high_b:,.0f}]."
            )
    else:
        km_clipped = km_raw

    km_per_year = float(km_clipped / (car_age + 1.0))

    brand = str(user_input["Brand"]).strip()
    model_name = str(user_input["Model"]).strip()
    location = str(user_input["Location"]).strip()
    fuel_type = str(user_input["Fuel_Type"]).strip()
    transmission = str(user_input["Transmission"]).strip()
    owner_str = str(user_input["Owner_Type"]).strip()

    owner_map = meta.get("owner_map", {"First": 1, "Second": 2, "Third": 3, "Fourth & Above": 4})
    owner_val = owner_map.get(owner_str, 1)

    row_dict = {
        "Location": location,
        "Kilometers_Driven": km_clipped,
        "Fuel_Type": fuel_type,
        "Transmission": transmission,
        "Owner_Type": owner_val,
        "Mileage": float(user_input["Mileage"]),
        "Engine": float(user_input["Engine"]),
        "Power": float(user_input["Power"]),
        "Brand": brand,
        "Model": model_name,
        "Car_Age": car_age,
        "Km_per_Year": km_per_year,
    }
    df_row = pd.DataFrame([row_dict])

    ohe_cols = meta.get("ohe_cols", ["Transmission", "Fuel_Type"])
    encoder = meta.get("encoder")
    if encoder is not None and all(c in df_row.columns for c in ohe_cols):
        encoded_arr = encoder.transform(df_row[ohe_cols])
        encoded_df = pd.DataFrame(
            encoded_arr, columns=encoder.get_feature_names_out(ohe_cols), index=df_row.index
        )
        df_row = pd.concat([df_row.drop(columns=ohe_cols), encoded_df], axis=1)

    target_encoders = meta.get("target_encoders", {})
    global_mean = float(target_encoders.get("global_mean", 2.0))
    brand_fallback = target_encoders.get("brand_fallback", {})
    loc_map = target_encoders.get("Location", {})
    brand_map = target_encoders.get("Brand", {})
    model_map = target_encoders.get("Model", {})

    if "Location" in df_row.columns:
        df_row["Location"] = float(loc_map.get(location, global_mean))
    if "Brand" in df_row.columns:
        df_row["Brand"] = float(brand_map.get(brand, global_mean))
    if "Model" in df_row.columns:
        if model_name in model_map:
            df_row["Model"] = float(model_map[model_name])
        elif brand in brand_fallback:
            df_row["Model"] = float(brand_fallback[brand])
        elif brand in brand_map:
            df_row["Model"] = float(brand_map[brand])
        else:
            df_row["Model"] = global_mean

    encoded_cols = meta.get("encoded_cols")
    if encoded_cols:
        for col in encoded_cols:
            if col not in df_row.columns:
                df_row[col] = 0.0
        df_row = df_row[encoded_cols]

    return df_row.astype(float), notes


def predict_car_all_models(user_input: dict, car_artifacts: dict) -> dict:
    meta = _get_car_meta(car_artifacts)
    x_encoded, prep_notes = preprocess_car_input(user_input, meta)
    results = {"prep_notes": prep_notes, "encoded_shape": x_encoded.shape, "models": {}}

    order = [
        ("knn_sklearn", "KNN Regressor (scikit-learn)"),
        ("lr_scratch", "Linear Regression (From Scratch)"),
        ("lr_sklearn", "Linear Regression (scikit-learn)"),
    ]

    for key, fallback_title in order:
        bundle = car_artifacts["models"].get(key)
        if bundle is None:
            results["models"][key] = {
                "status": "error",
                "title": fallback_title,
                "message": f"Artifact `{key}` is not loaded.",
            }
            continue
        try:
            model_name = bundle.get("model_name", fallback_title) if isinstance(bundle, dict) else fallback_title
            model = bundle["model"] if isinstance(bundle, dict) else bundle
            scaler = bundle.get("scaler") if isinstance(bundle, dict) else None
            poly = bundle.get("poly") if isinstance(bundle, dict) else None
            use_poly = bool(bundle.get("use_poly", False)) if isinstance(bundle, dict) else False

            if use_poly and poly is not None:
                x_step = poly.transform(x_encoded)
            else:
                x_step = x_encoded.to_numpy(dtype=float) if key == "knn_sklearn" else x_encoded

            x_scaled = scaler.transform(x_step) if scaler is not None else x_step
            log_pred = float(np.asarray(model.predict(x_scaled)).reshape(-1)[0])
            price_lakhs = float(np.expm1(log_pred))

            results["models"][key] = {
                "status": "ok",
                "title": model_name,
                "price_lakhs": price_lakhs,
                "log_pred": log_pred,
                "input_dims": x_scaled.shape[1],
            }
        except Exception as exc:
            results["models"][key] = {
                "status": "error",
                "title": fallback_title,
                "message": f"Prediction failed: {exc}",
            }

    return results


# --- C. English Spam Preprocessing & Inference ---
_SPAM_MONTHS_PAT = (
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"january|february|march|april|june|july|august|september|october|november|december)"
)
_SPAM_CONTRACTIONS = [
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"\bit's\b"), "it is"),
    (re.compile(r"\bthat's\b"), "that is"),
    (re.compile(r"\bwhat's\b"), "what is"),
    (re.compile(r"\bwhere's\b"), "where is"),
    (re.compile(r"\bhe's\b"), "he is"),
    (re.compile(r"\bshe's\b"), "she is"),
    (re.compile(r"\bthere's\b"), "there is"),
    (re.compile(r"\blet's\b"), "let us"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"'s\b"), ""),
    (re.compile(r"&"), " and "),
]
_SPAM_STOPWORDS = set(ENGLISH_STOP_WORDS) - {"call", "no", "not"}


def preprocess_english_spam(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", html.unescape(str(text)))
    cleaned = cleaned.lower()
    cleaned = re.sub(
        r"(?:https?://|www\.)\S+|\b\S+\.(?:com|co\.uk|net|org|uk)\b", " urltoken ", cleaned
    )
    cleaned = re.sub(
        r"(?:å)?[£$€]\s*\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s*(?:p|ppm|ppw|pence|pounds?)\b",
        " moneytoken ",
        cleaned,
    )
    cleaned = re.sub(
        rf"\b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_SPAM_MONTHS_PAT}(?:\s+\d{{2,4}})?\b",
        " datetoken ",
        cleaned,
    )
    cleaned = re.sub(r"\d{5,}", " phonetoken ", cleaned)
    cleaned = re.sub(r"\b\d+\b", " numtoken ", cleaned)
    for pat, repl in _SPAM_CONTRACTIONS:
        cleaned = pat.sub(repl, cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [
        w for w in cleaned.split() if w not in _SPAM_STOPWORDS and len(w) > 1
    ]
    return " ".join(tokens)


def predict_spam_all_models(raw_text: str, spam_artifacts: dict) -> dict:
    cleaned = preprocess_english_spam(raw_text)
    vec = spam_artifacts.get("vectorizer")
    svm = spam_artifacts.get("svm")
    lr = spam_artifacts.get("lr")

    out = {"cleaned_text": cleaned, "svm": None, "lr": None}
    if vec is None:
        out["svm"] = {"status": "error", "message": "TF-IDF vectorizer (`tfidf_vectorizer.joblib`) missing."}
        out["lr"] = {"status": "error", "message": "TF-IDF vectorizer (`tfidf_vectorizer.joblib`) missing."}
        return out

    x_tfidf = vec.transform([cleaned])

    # Linear SVM
    if svm is None:
        out["svm"] = {"status": "error", "message": "Linear SVM (`linear_svm_best.joblib`) missing."}
    else:
        try:
            pred_val = int(svm.predict(x_tfidf)[0])
            label = "SPAM" if pred_val == 1 else "HAM"
            has_proba = hasattr(svm, "predict_proba")
            prob_spam = float(svm.predict_proba(x_tfidf)[0][1]) if has_proba else None
            dec_score = (
                float(np.asarray(svm.decision_function(x_tfidf)).reshape(-1)[0])
                if hasattr(svm, "decision_function")
                else None
            )
            out["svm"] = {
                "status": "ok",
                "model_name": "Linear SVM (LinearSVC)",
                "label": label,
                "has_probability": has_proba,
                "probability": prob_spam,
                "decision_score": dec_score,
            }
        except Exception as exc:
            out["svm"] = {"status": "error", "message": f"Linear SVM inference error: {exc}"}

    # Logistic Regression
    if lr is None:
        out["lr"] = {
            "status": "error",
            "message": "Logistic Regression (`logistic_regression_best.joblib`) missing.",
        }
    else:
        try:
            pred_val, p = _safe_predict_classifier(lr, x_tfidf)
            label = "SPAM" if pred_val == 1 else "HAM"
            has_proba = p is not None
            probs_map = {}
            prob_spam = None
            if has_proba:
                classes = getattr(lr, "classes_", np.arange(len(p)))
                for cls_id, val in zip(classes, p):
                    cls_name = "SPAM" if int(cls_id) == 1 else "HAM"
                    probs_map[cls_name] = float(val)
                prob_spam = probs_map.get("SPAM", float(np.max(p)))
            out["lr"] = {
                "status": "ok",
                "model_name": "Logistic Regression",
                "label": label,
                "has_probability": has_proba,
                "probability": prob_spam,
                "probs_map": probs_map,
            }
        except Exception as exc:
            out["lr"] = {"status": "error", "message": f"Logistic Regression inference error: {exc}"}

    return out


# --- D. Arabic Sentiment Preprocessing & Inference ---
_ARABIC_STOPWORDS = {
    "في", "من", "الى", "إلى", "على", "عن", "مع", "هذا", "هذه", "ذلك", "تلك", "الذي", "التي",
    "ان", "إن", "أن", "كان", "كانت", "يكون", "تكون", "هو", "هي", "هم", "هن", "انا", "أنت",
    "انت", "نحن", "كما", "لكن", "او", "أو", "ثم", "قد", "لقد", "ماذا", "كل", "اي", "أي",
    "اى", "حتى", "بعد", "قبل", "بين", "عند", "علي", "لها", "له", "لهم", "فيه", "منه",
    "بها", "به", "وهو", "وهي", "تم", "يتم", "تمت", "هناك", "هنا", "جدا", "أيضا", "ايضا",
    "بشكل", "حول", "عبر", "خلال", "مثل", "اكثر", "أكثر", "معه", "عنه",
}
_ARABIC_NEGATIONS = {"لا", "ليس", "لم", "لن", "ما", "غير", "بدون"}
_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_DIGIT_TRANSLATION = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def preprocess_arabic_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text))
    t = html.unescape(t).translate(_DIGIT_TRANSLATION)
    t = re.sub(r"<[^>]+>", " ", t)
    t = _ARABIC_DIACRITICS.sub("", t).replace("ـ", "")
    t = re.sub(r"[إأٱآ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي").lower()
    t = re.sub(r"(?:https?://|www\.)\S+", " urltoken ", t, flags=re.I)
    t = re.sub(r"[^a-zA-Z\u0621-\u063A\u0641-\u064A\s]", " ", t)
    tokens = [
        w for w in t.split() if w in _ARABIC_NEGATIONS or (w not in _ARABIC_STOPWORDS and len(w) > 1)
    ]
    return " ".join(tokens)


def predict_arabic_sentiment(raw_text: str, arabic_artifacts: dict) -> dict:
    cleaned = preprocess_arabic_text(raw_text)
    vec = arabic_artifacts.get("vectorizer")
    svm = arabic_artifacts.get("svm")

    if vec is None or svm is None:
        return {
            "status": "error",
            "cleaned_text": cleaned,
            "message": "Arabic TF-IDF vectorizer or Linear SVM model is missing.",
        }

    try:
        x_tfidf = vec.transform([cleaned])
        pred_val = int(svm.predict(x_tfidf)[0])
        sentiment = "Positive" if pred_val == 1 else "Negative"
        has_proba = hasattr(svm, "predict_proba")
        prob_pos = float(svm.predict_proba(x_tfidf)[0][1]) if has_proba else None
        dec_score = (
            float(np.asarray(svm.decision_function(x_tfidf)).reshape(-1)[0])
            if hasattr(svm, "decision_function")
            else None
        )
        return {
            "status": "ok",
            "model_name": "Linear SVM (LinearSVC)",
            "cleaned_text": cleaned,
            "pred_code": pred_val,
            "sentiment": sentiment,
            "has_probability": has_proba,
            "probability": prob_pos,
            "decision_score": dec_score,
        }
    except Exception as exc:
        return {
            "status": "error",
            "cleaned_text": cleaned,
            "message": f"Arabic sentiment inference error: {exc}",
        }


# ==============================================================================
# 4. SIDEBAR NAVIGATION
# ==============================================================================
with st.sidebar:
    st.markdown("### 🧠 MULTI-MODAL ML")
    st.caption("Integrated Inference Workspace")
    st.markdown("---")

    nav_options = [
        ("Dashboard", "🏠 Dashboard"),
        ("Flower Classification", "🌸 Flower Classification"),
        ("Car Price Prediction", "🚗 Car Price Prediction"),
        ("Spam Detection", "✉️ Spam Detection"),
        ("Arabic Sentiment Analysis", "🗣️ Arabic Sentiment Analysis"),
        ("About", "ℹ️ About"),
    ]

    current_key = st.session_state.active_page
    labels_only = [lbl for _, lbl in nav_options]
    keys_only = [k for k, _ in nav_options]
    default_idx = keys_only.index(current_key) if current_key in keys_only else 0

    selected_label = st.radio(
        "Navigation",
        options=labels_only,
        index=default_idx,
        label_visibility="collapsed",
    )
    selected_key = keys_only[labels_only.index(selected_label)]
    if selected_key != st.session_state.active_page:
        st.session_state.active_page = selected_key
        st.rerun()

    st.markdown("---")
    st.caption("Mode: Live Inference Only (No Retraining)")


# ==============================================================================
# 5. PAGES / SECTIONS
# ==============================================================================
page = st.session_state.active_page

# --- DASHBOARD ---
if page == "Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">MULTI-MODAL ML PLATFORM</h1>
            <p class="hero-subtitle">An Integrated Machine Learning System for Image, Numeric, and Text-Based Predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="dash-card">
                <span class="card-badge">Image • 3 Models</span>
                <h3 class="card-title">🌸 Flower Image Classification</h3>
                <p class="card-desc">
                    Upload a flower image to run center-cropped HSV &amp; RGB color histogram extraction,
                    scaling, and PCA projections across KNN, Logistic Regression, and K-Means clustering.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Flower Classification →", key="btn_dash_flower", width="stretch"):
            navigate_to("Flower Classification")
            st.rerun()

        st.write("")

        st.markdown(
            """
            <div class="dash-card">
                <span class="card-badge">English NLP • 2 Models</span>
                <h3 class="card-title">✉️ English Spam Detection</h3>
                <p class="card-desc">
                    Paste an English message to normalize semantic tokens (URLs, money, dates, phone numbers),
                    transform via TF-IDF, and compare Linear SVM against Logistic Regression.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Spam Detection →", key="btn_dash_spam", width="stretch"):
            navigate_to("Spam Detection")
            st.rerun()

    with col2:
        st.markdown(
            """
            <div class="dash-card">
                <span class="card-badge">Numeric Regression • 3 Models</span>
                <h3 class="card-title">🚗 Car Price Prediction</h3>
                <p class="card-desc">
                    Enter vehicle attributes for target encoding, polynomial features (where applicable), and
                    scaling to compare KNN Regressor, Scratch Linear Regression, and scikit-learn Linear Regression.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Car Price Prediction →", key="btn_dash_car", width="stretch"):
            navigate_to("Car Price Prediction")
            st.rerun()

        st.write("")

        st.markdown(
            """
            <div class="dash-card">
                <span class="card-badge">Arabic NLP • Linear SVM</span>
                <h3 class="card-title">🗣️ Arabic Sentiment Analysis</h3>
                <p class="card-desc">
                    Evaluate Arabic product review text with RTL support, Arabic spelling normalization,
                    negation preservation, and TF-IDF + Linear SVM sentiment classification.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Arabic Sentiment Analysis →", key="btn_dash_arabic", width="stretch"):
            navigate_to("Arabic Sentiment Analysis")
            st.rerun()


# --- A. FLOWER IMAGE CLASSIFICATION ---
elif page == "Flower Classification":
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">🌸 Flower Image Classification</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                64×64 RGB resize → [0, 1] normalization → center-crop HSV + RGB histograms (96 features) → model-specific scaling &amp; PCA.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    flower_art = load_flower_artifacts()
    for err in flower_art["errors"]:
        st.warning(err)

    uploaded_file = st.file_uploader(
        "Upload a flower image",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    if uploaded_file is not None:
        try:
            pil_img = Image.open(uploaded_file).convert("RGB")
        except Exception as exc:
            st.error(f"Could not read uploaded image: {exc}")
            pil_img = None

        if pil_img is not None:
            left_col, right_col = st.columns([1, 1.5])
            with left_col:
                st.image(pil_img, caption=f"Uploaded Image ({pil_img.size[0]}×{pil_img.size[1]} px)", width="stretch")

            with right_col:
                res = predict_flower_all_models(pil_img, flower_art)
                st.markdown(f"**Extracted Feature Vector Shape:** `{res['raw_shape']}` (16-bin HSV + 16-bin RGB on center crop)")

                # 1. KNN Card
                knn_r = res["knn"]
                if knn_r and knn_r["status"] == "ok":
                    conf_str = (
                        f"Probability Confidence: <b>{knn_r['confidence']*100:.2f}%</b>"
                        if knn_r["confidence"] is not None
                        else "Probability estimates unavailable"
                    )
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{knn_r['model_name']}</div>
                            <div class="result-value">{knn_r['label']}</div>
                            <div class="result-meta">{conf_str} • PCA components: {knn_r['pca_dims']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif knn_r:
                    st.error(knn_r["message"])

                # 2. Logistic Regression Card
                lr_r = res["lr"]
                if lr_r and lr_r["status"] == "ok":
                    conf_str = (
                        f"Probability Confidence: <b>{lr_r['confidence']*100:.2f}%</b>"
                        if lr_r["confidence"] is not None
                        else "Probability estimates unavailable"
                    )
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{lr_r['model_name']}</div>
                            <div class="result-value">{lr_r['label']}</div>
                            <div class="result-meta">{conf_str} • PCA components: {lr_r['pca_dims']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif lr_r:
                    st.error(lr_r["message"])

                # 3. KMeans Cluster Card
                km_r = res["kmeans"]
                if km_r and km_r["status"] == "ok":
                    mapped_txt = (
                        f" • Mapped Class (majority cluster assignment): <b>{km_r['mapped_label']}</b>"
                        if km_r["mapped_label"] is not None
                        else " • No class label mapping available for this cluster"
                    )
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{km_r['model_name']}</div>
                            <div class="result-value">Cluster #{km_r['cluster']}</div>
                            <div class="result-meta">Unsupervised cluster assignment (not a supervised classifier){mapped_txt}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif km_r:
                    st.error(km_r["message"])

            all_classes = set()
            for m_key in ("knn", "lr"):
                item = res.get(m_key)
                if item and item.get("status") == "ok" and item.get("probs"):
                    all_classes.update(item["probs"].keys())

            if all_classes:
                classes_sorted = sorted(all_classes)
                fig = go.Figure()
                for m_key, m_label, color in [
                    ("knn", "KNN", "#3b82f6"),
                    ("lr", "Logistic Regression", "#8b5cf6"),
                ]:
                    item = res.get(m_key)
                    if item and item.get("status") == "ok" and item.get("probs"):
                        vals = [item["probs"].get(c, 0.0) * 100.0 for c in classes_sorted]
                        fig.add_trace(
                            go.Bar(
                                name=m_label,
                                x=classes_sorted,
                                y=vals,
                                marker_color=color,
                                text=[f"{v:.1f}%" for v in vals],
                                textposition="outside",
                            )
                        )
                fig.update_layout(
                    title="Predicted Class Probabilities (KNN vs. Logistic Regression)",
                    xaxis_title="Flower Class",
                    yaxis_title="Probability (%)",
                    yaxis=dict(range=[0, 112]),
                    barmode="group",
                    template="plotly_dark",
                    paper_bgcolor="rgba(15, 23, 42, 0.65)",
                    plot_bgcolor="rgba(15, 23, 42, 0.45)",
                    height=380,
                )
                st.plotly_chart(fig, width="stretch")


# --- B. CAR PRICE PREDICTION ---
elif page == "Car Price Prediction":
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">🚗 Car Price Prediction</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                Compare KNN Regressor, Scratch Linear Regression, and scikit-learn Linear Regression (target predicted in Lakhs; inverted via expm1).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    car_art = load_car_artifacts()
    for err in car_art["errors"]:
        st.warning(err)

    meta = _get_car_meta(car_art)
    max_year = int(meta.get("max_year", 2019))
    brand_opts = meta.get("brand_options") or ["Maruti", "Hyundai", "Honda", "Audi", "BMW", "Toyota", "Mahindra"]
    model_opts = meta.get("model_options") or ["Swift VDI", "Creta 1.6", "City 1.5", "A4 New", "XUV500 W8"]
    loc_opts = meta.get("location_options") or ["Mumbai", "Pune", "Chennai", "Delhi", "Bangalore"]
    fuel_opts = meta.get("fuel_options") or ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
    trans_opts = meta.get("transmission_options") or ["Manual", "Automatic"]
    owner_opts = meta.get("owner_options") or ["First", "Second", "Third", "Fourth & Above"]

    with st.form("car_price_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            brand = st.selectbox("Brand", options=brand_opts)
            model_val = st.selectbox("Model", options=model_opts)
            location = st.selectbox("Location", options=loc_opts)
            year = st.number_input("Year", min_value=1990, max_value=max_year, value=min(2015, max_year), step=1)
        with c2:
            km_driven = st.number_input("Kilometers_Driven", min_value=0, max_value=10000000, value=45000, step=1000)
            fuel_type = st.selectbox("Fuel_Type", options=fuel_opts)
            transmission = st.selectbox("Transmission", options=trans_opts)
            owner_type = st.selectbox("Owner_Type", options=owner_opts)
        with c3:
            mileage = st.number_input("Mileage (kmpl / km/kg)", min_value=0.1, max_value=60.0, value=18.5, step=0.1, format="%.2f")
            engine = st.number_input("Engine (CC)", min_value=200.0, max_value=8000.0, value=1498.0, step=10.0, format="%.1f")
            power = st.number_input("Power (bhp)", min_value=10.0, max_value=1000.0, value=110.0, step=1.0, format="%.2f")

        submitted = st.form_submit_button("Predict Car Price Across All Models", width="stretch")

    if submitted:
        user_payload = {
            "Brand": brand,
            "Model": model_val,
            "Location": location,
            "Year": year,
            "Kilometers_Driven": km_driven,
            "Fuel_Type": fuel_type,
            "Transmission": transmission,
            "Owner_Type": owner_type,
            "Mileage": mileage,
            "Engine": engine,
            "Power": power,
        }
        car_res = predict_car_all_models(user_payload, car_art)

        for note in car_res["prep_notes"]:
            st.info(note)

        card_cols = st.columns(3)
        chart_names = []
        chart_prices = []
        chart_colors = ["#3b82f6", "#a855f7", "#06b6d4"]

        for m_key, col_container in zip(["knn_sklearn", "lr_scratch", "lr_sklearn"], card_cols):
            m_info = car_res["models"].get(m_key)
            with col_container:
                if m_info and m_info["status"] == "ok":
                    price_val = m_info["price_lakhs"]
                    chart_names.append(m_info["title"])
                    chart_prices.append(price_val)
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{m_info['title']}</div>
                            <div class="result-value">₹ {price_val:,.2f} Lakhs</div>
                            <div class="result-meta">Input features: {m_info['input_dims']} • Log1p pred: {m_info['log_pred']:.4f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif m_info:
                    st.error(f"**{m_info['title']}**: {m_info['message']}")

        if len(chart_prices) >= 2:
            spread = max(chart_prices) - min(chart_prices)
            st.markdown(
                f"""
                <div class="info-callout">
                    <b>Model Price Spread:</b> Minimum prediction is <b>₹ {min(chart_prices):,.2f} Lakhs</b> and
                    maximum prediction is <b>₹ {max(chart_prices):,.2f} Lakhs</b> (spread: <b>₹ {spread:,.2f} Lakhs</b>).
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            fig_car = go.Figure(
                data=[
                    go.Bar(
                        x=chart_names,
                        y=chart_prices,
                        marker_color=chart_colors[: len(chart_prices)],
                        text=[f"₹ {p:,.2f} L" for p in chart_prices],
                        textposition="outside",
                    )
                ]
            )
            max_y = max(chart_prices) * 1.18 if max(chart_prices) > 0 else 10.0
            fig_car.update_layout(
                title="Predicted Car Price Comparison (Lakhs)",
                xaxis_title="Regression Model",
                yaxis_title="Predicted Price (Lakhs)",
                yaxis=dict(range=[0, max_y]),
                template="plotly_dark",
                paper_bgcolor="rgba(15, 23, 42, 0.65)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                height=390,
            )
            st.plotly_chart(fig_car, width="stretch")


# --- C. ENGLISH SPAM DETECTION ---
elif page == "Spam Detection":
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">✉️ English Spam Detection</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                HTML unescape → lowercase → semantic tokens (urltoken, moneytoken, datetoken, phonetoken, numtoken) → contraction expansion → stopword filter (keeps call, no, not) → TF-IDF.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    spam_art = load_spam_artifacts()
    for err in spam_art["errors"]:
        st.warning(err)

    spam_input = st.text_area(
        "Paste an English SMS or email message to analyze",
        height=140,
        placeholder="Example: URGENT! You have won a £1,000 cash prize. Call 08001234567 today to claim!",
    )

    if st.button("Classify Message", key="btn_classify_spam", type="primary"):
        if not spam_input.strip():
            st.warning("Please enter a non-empty English message.")
        else:
            s_res = predict_spam_all_models(spam_input, spam_art)
            st.markdown(f"**Preprocessed Text:** `{s_res['cleaned_text'] or '(empty after cleaning)'}`")
            st.write("")

            c_svm, c_lr = st.columns(2)

            svm_r = s_res["svm"]
            with c_svm:
                if svm_r and svm_r["status"] == "ok":
                    badge_cls = "pill-negative" if svm_r["label"] == "SPAM" else "pill-positive"
                    if svm_r["has_probability"] and svm_r["probability"] is not None:
                        extra_line = f"SPAM Probability: <b>{svm_r['probability']*100:.2f}%</b>"
                    elif svm_r["decision_score"] is not None:
                        extra_line = (
                            f"Decision Function Score: <b>{svm_r['decision_score']:+.4f}</b> "
                            f"(LinearSVC does not output calibrated class probabilities)"
                        )
                    else:
                        extra_line = "Class prediction only (probability unavailable)"

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{svm_r['model_name']}</div>
                            <div class="result-value"><span class="{badge_cls}">{svm_r['label']}</span></div>
                            <div class="result-meta">{extra_line}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif svm_r:
                    st.error(svm_r["message"])

            lr_r = s_res["lr"]
            with c_lr:
                if lr_r and lr_r["status"] == "ok":
                    badge_cls = "pill-negative" if lr_r["label"] == "SPAM" else "pill-positive"
                    if lr_r["has_probability"] and lr_r["probability"] is not None:
                        extra_line = f"SPAM Probability: <b>{lr_r['probability']*100:.2f}%</b>"
                    else:
                        extra_line = "Probability unavailable"

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{lr_r['model_name']}</div>
                            <div class="result-value"><span class="{badge_cls}">{lr_r['label']}</span></div>
                            <div class="result-meta">{extra_line}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif lr_r:
                    st.error(lr_r["message"])

            if (
                svm_r
                and lr_r
                and svm_r.get("status") == "ok"
                and lr_r.get("status") == "ok"
                and svm_r["label"] != lr_r["label"]
            ):
                st.info(
                    f"Model disagreement detected: **Linear SVM** predicted **{svm_r['label']}**, "
                    f"whereas **Logistic Regression** predicted **{lr_r['label']}**."
                )


# --- D. ARABIC SENTIMENT ANALYSIS ---
elif page == "Arabic Sentiment Analysis":
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">🗣️ Arabic Sentiment Analysis</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                Arabic normalization, diacritic/tatweel removal, negation preservation (لا، ليس، لم، لن، ما، غير، بدون), and TF-IDF + Linear SVM.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ar_art = load_arabic_artifacts()
    for err in ar_art["errors"]:
        st.warning(err)

    st.markdown('<div class="rtl-box">', unsafe_allow_html=True)
    arabic_input = st.text_area(
        "أدخل مراجعة أو نصاً باللغة العربية لتحليل المشاعر",
        height=140,
        placeholder="مثال: المنتج ممتاز جداً وجودته عالية، لكن التوصيل تأخر قليلاً.",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Analyze Arabic Sentiment", key="btn_analyze_arabic", type="primary"):
        if not arabic_input.strip():
            st.warning("يرجى إدخال نص عربي غير فارغ قبل التحليل.")
        else:
            ar_res = predict_arabic_sentiment(arabic_input, ar_art)
            if ar_res["status"] == "ok":
                is_pos = ar_res["sentiment"] == "Positive"
                pill_cls = "pill-positive" if is_pos else "pill-negative"
                ar_label_display = "إيجابي (Positive)" if is_pos else "سلبي (Negative)"

                if ar_res["has_probability"] and ar_res["probability"] is not None:
                    score_line = f"Positive Sentiment Probability: <b>{ar_res['probability']*100:.2f}%</b>"
                elif ar_res["decision_score"] is not None:
                    score_line = (
                        f"SVM Decision Score: <b>{ar_res['decision_score']:+.4f}</b> "
                        f"(Positive margin when &gt; 0, Negative when &lt; 0)"
                    )
                else:
                    score_line = "Sentiment label prediction only"

                st.markdown(
                    f"""
                    <div class="result-card rtl-box">
                        <div class="result-model-name">{ar_res['model_name']} • النموذج الوحيد المعتمد</div>
                        <div class="result-value"><span class="{pill_cls}">{ar_label_display}</span></div>
                        <div class="result-meta">{score_line}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="info-callout rtl-box"><b>النص بعد المعالجة العربية:</b> <code>{ar_res["cleaned_text"] or "(فارغ)"}</code></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.error(ar_res["message"])


# --- ABOUT ---
elif page == "About":
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">ℹ️ About MULTI-MODAL ML PLATFORM</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                Inference architecture and saved model inventory across all four university project tracks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="info-callout">
            <b>Project Root:</b> <code>{PROJECT_ROOT}</code><br>
            <b>Execution Mode:</b> Live inference using pre-trained artifacts only. Original training CSV/image datasets are not required at runtime, and no synthetic or fabricated evaluation metrics are displayed.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    inventory_df = pd.DataFrame(
        [
            {
                "Project": "1. Flower Image Classification",
                "Models": "KNN, Logistic Regression, K-Means",
                "Artifact Path": str(IMAGE_MODEL_DIR),
            },
            {
                "Project": "2. Car Price Prediction",
                "Models": "KNN Regressor (scikit-learn), Linear Regression (Scratch), Linear Regression (scikit-learn)",
                "Artifact Path": str(NUMERIC_MODEL_DIR),
            },
            {
                "Project": "3. English Spam Detection",
                "Models": "Linear SVM, Logistic Regression + TF-IDF Vectorizer",
                "Artifact Path": str(SPAM_MODEL_DIR),
            },
            {
                "Project": "4. Arabic Sentiment Analysis",
                "Models": "Linear SVM + TF-IDF Vectorizer",
                "Artifact Path": str(ARABIC_MODEL_DIR),
            },
        ]
    )
    st.dataframe(inventory_df, width="stretch", hide_index=True)