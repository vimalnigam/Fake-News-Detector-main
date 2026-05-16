#!/usr/bin/env python3
"""
Streamlit Web App — Based Fake News & Misinformation Detector.

Launch:
    streamlit run src/streamlit_app.py
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_clean import clean_text


# ──────────────── Path helpers ────────────────
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_paths():
    out = project_root() / "outputs"
    return {
        "pipeline": out / "pipeline.joblib",
        "model": out / "model.joblib",
        "vectorizer": out / "vectorizer.joblib",
        "metrics": out / "metrics.json",
    }


def load_pipeline_or_parts(pipeline_path, model_path, vectorizer_path):
    if pipeline_path and pipeline_path.exists():
        return joblib.load(pipeline_path), None, None
    if model_path.exists() and vectorizer_path.exists():
        return None, joblib.load(model_path), joblib.load(vectorizer_path)
    return None, None, None


def load_metrics(metrics_path: Path) -> dict | None:
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def get_top_features(pipe, clf, vec, text: str, top_n: int = 10):
    """Extract top TF-IDF features contributing to the prediction."""
    if pipe is not None:
        vectorizer = pipe.named_steps["tfidf"]
        classifier = pipe.named_steps["clf"]
    else:
        vectorizer = vec
        classifier = clf

    tfidf_vector = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()

    # Get non-zero features and their TF-IDF weights
    nonzero_indices = tfidf_vector.nonzero()[1]
    if len(nonzero_indices) == 0:
        return [], []

    weights = []
    names = []
    for idx in nonzero_indices:
        weights.append(float(tfidf_vector[0, idx]))
        names.append(feature_names[idx])

    # Sort by weight descending
    sorted_pairs = sorted(zip(names, weights), key=lambda x: x[1], reverse=True)
    top_names = [p[0] for p in sorted_pairs[:top_n]]
    top_weights = [p[1] for p in sorted_pairs[:top_n]]

    return top_names, top_weights


# ──────────────── Custom CSS ────────────────
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Hero header */
    .hero-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -0.5px;
    }

    .hero-subtitle {
        text-align: center;
        color: #8b95a5;
        font-size: 1rem;
        font-weight: 400;
        margin-top: 4px;
        margin-bottom: 24px;
    }

    /* Glassmorphism card */
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(12px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 24px;
        margin: 12px 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.12);
    }

    /* Verdict banner */
    .verdict-real {
        background: linear-gradient(135deg, #00c853 0%, #00e676 100%);
        color: white;
        padding: 20px 28px;
        border-radius: 14px;
        text-align: center;
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: 1px;
        box-shadow: 0 6px 24px rgba(0, 200, 83, 0.3);
        margin: 16px 0;
        animation: slideIn 0.4s ease-out;
    }

    .verdict-fake {
        background: linear-gradient(135deg, #ff1744 0%, #ff5252 100%);
        color: white;
        padding: 20px 28px;
        border-radius: 14px;
        text-align: center;
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: 1px;
        box-shadow: 0 6px 24px rgba(255, 23, 68, 0.3);
        margin: 16px 0;
        animation: slideIn 0.4s ease-out;
    }

    @keyframes slideIn {
        from { opacity: 0; transform: translateY(-12px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* Probability bar */
    .prob-container {
        background: rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 4px;
        margin: 8px 0;
        overflow: hidden;
    }

    .prob-bar-real {
        height: 28px;
        border-radius: 8px;
        background: linear-gradient(90deg, #00c853, #69f0ae);
        transition: width 0.6s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        font-size: 0.85rem;
        color: white;
    }

    .prob-bar-fake {
        height: 28px;
        border-radius: 8px;
        background: linear-gradient(90deg, #ff1744, #ff8a80);
        transition: width 0.6s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        font-size: 0.85rem;
        color: white;
    }

    /* Keyword chip */
    .keyword-chip {
        display: inline-block;
        background: rgba(102, 126, 234, 0.15);
        color: #667eea;
        padding: 5px 14px;
        border-radius: 20px;
        margin: 3px 4px;
        font-size: 0.85rem;
        font-weight: 500;
        border: 1px solid rgba(102, 126, 234, 0.25);
    }

    /* Metric card */
    .metric-box {
        background: rgba(255,255,255,0.04);
        border-radius: 10px;
        padding: 14px 16px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.06);
        margin: 4px 0;
    }
    .metric-box .value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-box .label {
        font-size: 0.78rem;
        color: #8b95a5;
        margin-top: 2px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    .sidebar-header {
        font-size: 0.85rem;
        font-weight: 600;
        color: #667eea;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin: 16px 0 8px 0;
    }

    /* Footer */
    .footer-text {
        text-align: center;
        color: #555;
        font-size: 0.75rem;
        margin-top: 32px;
        padding-top: 16px;
        border-top: 1px solid rgba(255,255,255,0.06);
    }

    /* Hide default streamlit header */
    header[data-testid="stHeader"] {
        background: transparent;
    }
</style>
"""


# ──────────────── Main App ────────────────
def main():
    dp = default_paths()

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--pipeline", default=str(dp["pipeline"]))
    ap.add_argument("--model", default=str(dp["model"]))
    ap.add_argument("--vectorizer", default=str(dp["vectorizer"]))
    args, _ = ap.parse_known_args()

    pipeline_path = Path(args.pipeline).resolve()
    model_path = Path(args.model).resolve()
    vectorizer_path = Path(args.vectorizer).resolve()
    metrics_path = dp["metrics"]

    # ── Page config ──
    st.set_page_config(
        page_title="Fake News Detector",
        page_icon="🛡️",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    # Inject CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ── Load model ──
    pipe, clf, vec = load_pipeline_or_parts(pipeline_path, model_path, vectorizer_path)
    metrics = load_metrics(metrics_path)
    model_loaded = pipe is not None or (clf is not None and vec is not None)

    # ── Sidebar ──
    with st.sidebar:
        st.markdown('<div class="sidebar-header">🛡️ Model Info</div>', unsafe_allow_html=True)

        if model_loaded:
            st.success("Model loaded successfully")
            if metrics:
                acc = metrics.get("accuracy", 0)
                roc = metrics.get("roc_auc", 0)
                f1_mean = metrics.get("cv_f1_macro_mean", 0)
                model_type = metrics.get("model_type", "Unknown")
                train_sz = metrics.get("train_size", "?")
                test_sz = metrics.get("test_size", "?")

                st.markdown(f"**Model:** {model_type}")
                st.markdown(f"**Train/Test:** {train_sz} / {test_sz} samples")

                st.markdown('<div class="sidebar-header">📊 Performance</div>', unsafe_allow_html=True)

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(
                        f'<div class="metric-box"><div class="value">{acc:.1%}</div><div class="label">Accuracy</div></div>',
                        unsafe_allow_html=True,
                    )
                with col2:
                    st.markdown(
                        f'<div class="metric-box"><div class="value">{roc:.3f}</div><div class="label">ROC-AUC</div></div>',
                        unsafe_allow_html=True,
                    )

                col3, col4 = st.columns(2)
                with col3:
                    st.markdown(
                        f'<div class="metric-box"><div class="value">{f1_mean:.3f}</div><div class="label">CV F1-macro</div></div>',
                        unsafe_allow_html=True,
                    )
                with col4:
                    report = metrics.get("report", {})
                    fake_prec = report.get("FAKE", {}).get("precision", 0)
                    st.markdown(
                        f'<div class="metric-box"><div class="value">{fake_prec:.3f}</div><div class="label">FAKE Precision</div></div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.error("Model not loaded")

        # st.markdown('<div class="sidebar-header">⚙️ Settings</div>', unsafe_allow_html=True)
        # threshold = st.slider(
        #     "FAKE detection threshold",
        #     min_value=0.10,
        #     max_value=0.90,
        #     value=0.50,
        #     step=0.01,
        #     help="Lower = more sensitive to fake news (more false positives). Higher = more conservative.",
        # )

        st.markdown('<div class="sidebar-header">ℹ️ About</div>', unsafe_allow_html=True)
        st.markdown(
            "This detector uses **TF-IDF** feature extraction with a "
            "**PassiveAggressiveClassifier** to classify news articles. "
            "It analyzes linguistic patterns, word frequencies, and writing style.",
            unsafe_allow_html=True
        )

    # ── Main Content ──
    st.markdown('<h1 class="hero-title">Fake News Detector</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Paste any news article or headline below to analyze its credibility using AI</p>',
        unsafe_allow_html=True,
    )

    if not model_loaded:
        st.error(
            "⚠️ **Model artifacts not found.**\n\n"
            "Train the model first:\n"
            "```\npython src/train_model.py --real data/True.csv --fake data/Fake.csv --text-col text --outdir outputs\n```"
        )
        st.stop()

    # Input area
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    txt = st.text_area(
        "📝 Enter news text",
        height=180,
        placeholder="Paste a news headline or full article here...\n\nExample: The government announced a new policy to reduce carbon emissions by 50% by 2030.",
        label_visibility="collapsed",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    with col_btn2:
        analyze_btn = st.button("🔍  Analyze Article", use_container_width=True, type="primary")

    # ── Analysis ──
    if analyze_btn and txt.strip():
        with st.spinner("Analyzing with AI..."):
            cleaned = clean_text(txt)

            if pipe is not None:
                prob_fake = float(pipe.predict_proba([cleaned])[0, 1])
            else:
                X = vec.transform([cleaned])
                prob_fake = float(clf.predict_proba(X)[0, 1])

            prob_real = 1.0 - prob_fake
            label = "FAKE" if prob_fake >= 0.50 else "REAL"

        # Verdict banner
        if label == "REAL":
            st.markdown(
                '<div class="verdict-real">✅ VERDICT: LIKELY REAL</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="verdict-fake">🚨 VERDICT: LIKELY FAKE</div>',
                unsafe_allow_html=True,
            )

        # Probability breakdown
        st.markdown("#### Confidence Breakdown")
        col_r, col_f = st.columns(2)
        with col_r:
            pct_r = max(prob_real * 100, 1)
            st.markdown(
                f'<div class="prob-container">'
                f'<div class="prob-bar-real" style="width:{pct_r:.0f}%">{prob_real:.1%} Real</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with col_f:
            pct_f = max(prob_fake * 100, 1)
            st.markdown(
                f'<div class="prob-container">'
                f'<div class="prob-bar-fake" style="width:{pct_f:.0f}%">{prob_fake:.1%} Fake</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Detail metrics row
        st.markdown("---")
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.markdown(
                f'<div class="metric-box"><div class="value">{prob_fake:.1%}</div>'
                f'<div class="label">Fake Probability</div></div>',
                unsafe_allow_html=True,
            )
        # with mc2:
        #     st.markdown(
        #         f'<div class="metric-box"><div class="value">{threshold:.2f}</div>'
        #         f'<div class="label">Threshold</div></div>',
        #         unsafe_allow_html=True,
        #     )
        with mc3:
            confidence = max(prob_fake, prob_real)
            st.markdown(
                f'<div class="metric-box"><div class="value">{confidence:.1%}</div>'
                f'<div class="label">Model Confidence</div></div>',
                unsafe_allow_html=True,
            )

        # Keyword explainability
        st.markdown("---")
        st.markdown("#### 🔑 Top Keywords Driving This Prediction")
        top_names, top_weights = get_top_features(pipe, clf, vec, cleaned, top_n=12)

        if top_names:
            chips_html = "".join(
                f'<span class="keyword-chip">{name} ({w:.2f})</span>'
                for name, w in zip(top_names, top_weights)
            )
            st.markdown(chips_html, unsafe_allow_html=True)
            st.caption(
                "These are the highest TF-IDF weighted terms in your text. "
                "They represent the words that most influenced the model's decision."
            )
        else:
            st.info("No significant keywords detected. Try entering a longer text.")

    elif analyze_btn:
        st.warning("Please enter some text to analyze.")

    # Footer
    st.markdown(
        '<div class="footer-text">'
        'AI Fake News Detector • TF-IDF + PassiveAggressiveClassifier • Built with Streamlit'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
