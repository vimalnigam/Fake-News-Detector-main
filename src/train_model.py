#!/usr/bin/env python3
"""
Train Fake News Detector with TF-IDF + PassiveAggressiveClassifier.

Usage:
    python src/train_model.py --real data/True.csv --fake data/Fake.csv --text-col text --outdir outputs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Final, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

# Add src/ to path so we can import text_clean
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_clean import clean_text

# -----------------------------
# Constants
# -----------------------------
LABELS: Final[Tuple[str, str]] = ("REAL", "FAKE")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv_any(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Read CSV with encoding fallback."""
    try:
        return pd.read_csv(path, nrows=nrows, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, nrows=nrows, encoding="latin-1")


def pick_text_column(df: pd.DataFrame, preferred: str) -> str:
    """Find the best text column in the dataframe."""
    if preferred in df.columns:
        return preferred
    for alt in ("combined_text", "text", "content", "article", "body"):
        if alt in df.columns:
            return alt
    if "title" in df.columns:
        return "title"
    raise ValueError(
        f"No suitable text column found. Available columns: {list(df.columns)[:20]}"
    )


# -----------------------------
# Plot utilities
# -----------------------------
def plot_confusion_matrix(
    cm: np.ndarray, out: Path, title: str = "Confusion Matrix"
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(LABELS, fontsize=11)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(LABELS, fontsize=11)

    # Annotate cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(
                j, i, int(cm[i, j]),
                ha="center", va="center", fontsize=16, fontweight="bold", color=color,
            )

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_curve(
    x: np.ndarray, y: np.ndarray, out: Path,
    title: str, xlabel: str, ylabel: str,
    auc_value: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    label = f"AUC = {auc_value:.3f}" if auc_value is not None else None
    ax.plot(x, y, linewidth=2, color="#1f77b4", label=label)
    if "ROC" in title:
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Random")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Main training routine
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train Fake News Detector with TF-IDF + PassiveAggressiveClassifier"
    )
    ap.add_argument("--real", required=True, help="Path to True.csv")
    ap.add_argument("--fake", required=True, help="Path to Fake.csv")
    ap.add_argument(
        "--text-col", default="text",
        help="Name of the text column. Default: text",
    )
    ap.add_argument("--outdir", default="outputs", help="Output directory")
    ap.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction of data for test set. Default: 0.2",
    )
    a = ap.parse_args()

    outdir = ensure_dir(Path(a.outdir))
    charts = ensure_dir(outdir / "charts")

    # ─── 1) Load data ───────────────────────────────────────────
    print("Loading datasets...")
    df_real = read_csv_any(Path(a.real))
    df_fake = read_csv_any(Path(a.fake))
    print(f"  Real news: {len(df_real)} rows | Fake news: {len(df_fake)} rows")

    # ─── 2) Build combined text column ──────────────────────────
    text_col = pick_text_column(df_real, a.text_col)
    for df in (df_real, df_fake):
        title = df["title"].fillna("") if "title" in df.columns else pd.Series([""] * len(df))
        txt = df[text_col].fillna("") if text_col in df.columns else pd.Series([""] * len(df))
        df["combined_text"] = (title.astype(str) + " " + txt.astype(str)).str.strip()

    # ─── 3) Apply text cleaning ─────────────────────────────────
    print("Cleaning text (stopword removal + stemming)...")
    for df in (df_real, df_fake):
        df["clean_text"] = df["combined_text"].apply(clean_text)

    # ─── 4) Prepare X, y ────────────────────────────────────────
    X = pd.concat([df_real["clean_text"], df_fake["clean_text"]], ignore_index=True)
    y = np.array([0] * len(df_real) + [1] * len(df_fake))  # 0=REAL, 1=FAKE

    # Drop any empty rows after cleaning
    mask = X.str.len() > 0
    X = X[mask].reset_index(drop=True)
    y = y[mask.values]
    print(f"  Total samples after cleaning: {len(X)}")

    # ─── 5) Train / Test split ──────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=a.test_size, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # ─── 6) Pipeline: TF-IDF + CalibratedPassiveAggressive ─────
    #   PassiveAggressiveClassifier is excellent for text but has no
    #   predict_proba; we wrap it with CalibratedClassifierCV to get
    #   probability estimates for the Streamlit UI.
    base_clf = PassiveAggressiveClassifier(
        max_iter=100,
        C=0.5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    pipe = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    sublinear_tf=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_df=0.85,
                    min_df=2,
                    max_features=50_000,
                ),
            ),
            (
                "clf",
                CalibratedClassifierCV(base_clf, cv=3),
            ),
        ]
    )

    # ─── 7) 5-fold CV on training split ─────────────────────────
    print("Running 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
    print(f"  CV F1-macro: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

    # ─── 8) Fit on full training split ──────────────────────────
    print("Training final model on full training set...")
    pipe.fit(X_train, y_train)

    # ─── 9) Evaluate on hold-out test split ─────────────────────
    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    avg_prec = average_precision_score(y_test, y_prob)

    metrics = {
        "accuracy": float(acc),
        "roc_auc": float(roc),
        "avg_precision": float(avg_prec),
        "cv_f1_macro_mean": float(cv_f1.mean()),
        "cv_f1_macro_std": float(cv_f1.std()),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "model_type": "PassiveAggressiveClassifier (calibrated)",
        "report": classification_report(
            y_test, y_pred, target_names=LABELS, output_dict=True
        ),
    }

    print(f"\n{'='*50}")
    print(f"  Test Accuracy:     {acc:.4f}")
    print(f"  Test ROC-AUC:      {roc:.4f}")
    print(f"  Test Avg Precision:{avg_prec:.4f}")
    print(f"  CV F1-macro:       {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
    print(f"{'='*50}\n")

    # ─── 10) Save metrics and charts ────────────────────────────
    (outdir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, charts / "confusion_matrix.png")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plot_curve(
        fpr, tpr, charts / "roc_curve.png",
        "ROC Curve", "False Positive Rate", "True Positive Rate",
        auc_value=roc,
    )

    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    plot_curve(
        rec, prec, charts / "pr_curve.png",
        "Precision-Recall Curve", "Recall", "Precision",
        auc_value=avg_prec,
    )

    # ─── 11) Persist artifacts ──────────────────────────────────
    joblib.dump(pipe, outdir / "pipeline.joblib")

    # Also save parts separately for CLI compatibility
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    joblib.dump(vec, outdir / "vectorizer.joblib")
    joblib.dump(clf, outdir / "model.joblib")

    print(f"Artifacts saved to: {outdir.resolve()}")
    print("Training complete!")


if __name__ == "__main__":
    main()
