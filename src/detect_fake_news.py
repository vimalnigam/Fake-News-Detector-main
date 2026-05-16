#!/usr/bin/env python3
"""
CLI script to detect fake news for a single text input.

Usage:
    python src/detect_fake_news.py --pipeline outputs/pipeline.joblib --text "Your news text here"
    python src/detect_fake_news.py --model outputs/model.joblib --vectorizer outputs/vectorizer.joblib --text "Your news text here"
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import joblib

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_clean import clean_text


def load_pipeline_or_parts(pipeline_path: str | None,
                           model_path: str | None,
                           vectorizer_path: str | None):
    """Load either a full pipeline or separate model+vectorizer artifacts."""
    if pipeline_path:
        pipe = joblib.load(pipeline_path)
        return pipe, None, None
    # fallback to separate artifacts
    if not (model_path and vectorizer_path):
        raise ValueError(
            "Provide --pipeline OR both --model and --vectorizer."
        )
    clf = joblib.load(model_path)
    vec = joblib.load(vectorizer_path)
    return None, clf, vec


def predict_text(pipe, clf, vec, text: str, threshold: float) -> dict:
    """Run prediction and return label, probability, threshold."""
    s = clean_text(text)

    if pipe is not None:
        prob = float(pipe.predict_proba([s])[0, 1])
    else:
        X = vec.transform([s])
        prob = float(clf.predict_proba(X)[0, 1])

    label = "FAKE" if prob >= threshold else "REAL"
    return {"label": label, "fake_probability": prob, "threshold": threshold}


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect fake news for a single text.")
    ap.add_argument("--pipeline", help="Path to pipeline.joblib (preferred).")
    ap.add_argument("--model", help="Path to model.joblib (fallback).")
    ap.add_argument("--vectorizer", help="Path to vectorizer.joblib (fallback).")
    ap.add_argument("--text", required=True, help="Headline or article text.")
    ap.add_argument("--threshold", type=float, default=0.50,
                    help="Decision threshold for FAKE (default: 0.00).")
    args = ap.parse_args()

    pipe, clf, vec = load_pipeline_or_parts(args.pipeline, args.model, args.vectorizer)
    result = predict_text(pipe, clf, vec, args.text, args.threshold)

    print(f"Label: {result['label']} | "
          f"Fake probability: {result['fake_probability']:.3f} | "
          f"Threshold: {result['threshold']:.2f}")


if __name__ == "__main__":
    main()
