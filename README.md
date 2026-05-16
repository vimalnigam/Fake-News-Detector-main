# 🛡️ AI-Based Fake News & Misinformation Detector

Detect fake vs real news articles using Machine Learning, TF-IDF feature extraction, and PassiveAggressiveClassifier — complete with training scripts, evaluation charts, keyword explainability, and a premium interactive Streamlit web app.

---

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset](#dataset)
- [Training the Model](#training-the-model)
- [Evaluation & Charts](#evaluation--charts)
- [How It Works](#how-it-works)
- [Running the Streamlit App](#running-the-streamlit-app)
- [CLI Prediction](#cli-prediction)
- [Code Modules](#code-modules)
- [Technologies Used](#technologies-used)
- [License](#license)

---

## Overview

The **AI-Based Fake News & Misinformation Detector** is a complete end-to-end **Natural Language Processing (NLP)** project that classifies news articles as **REAL** or **FAKE**.

It combines:
- **Text preprocessing** with stopword removal, Porter stemming, and regex-based cleaning
- **TF-IDF (1–2 grams) feature extraction** with 50,000 max features
- **PassiveAggressiveClassifier** (calibrated for probability output) — specifically designed for text classification
- **Proper 80/20 train/test split** with stratified sampling
- **5-fold cross-validation** for robust performance estimation
- **Keyword explainability** — shows top TF-IDF features driving each prediction
- **Premium Streamlit web app** with dark theme, animated verdicts, and real-time analysis

---

## Project Structure

```
fake-news-detector/
│
├── data/
│   ├── True.csv                 # Real news (999 rows)
│   ├── Fake.csv                 # Fake news (999 rows)
│
├── outputs/
│   ├── pipeline.joblib          # Full pipeline (TF-IDF + Classifier)
│   ├── model.joblib             # Trained classifier (separate)
│   ├── vectorizer.joblib        # TF-IDF vectorizer (separate)
│   ├── metrics.json             # Model performance report
│   └── charts/
│       ├── confusion_matrix.png
│       ├── roc_curve.png
│       └── pr_curve.png
│
├── src/
│   ├── text_clean.py            # NLP text preprocessing (stopwords, stemming, regex)
│   ├── utils.py                 # I/O helpers
│   ├── train_model.py           # Training and evaluation script
│   ├── detect_fake_news.py      # CLI prediction script
│   └── streamlit_app.py         # Premium Streamlit web application
│
├── requirements.txt
└── README.md
```

---

## Installation

### Clone the Repository
```bash
git clone https://github.com/yourusername/fake-news-detector.git
cd fake-news-detector
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Dataset

| File | Type | Rows | Columns |
|------|------|------|----------|
| `True.csv` | Real news | 999 | `text`, `subject`, `date` |
| `Fake.csv` | Fake news | 999 | `text`, `subject`, `date` |

> **Dataset Source:**  
> This project uses the [*Fake and Real News Dataset*](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) by **Clément Bisaillon** (Kaggle).  
> Data was cleaned and **downsampled to 999 REAL and 999 FAKE** news articles for balanced training.  
> Used purely for **educational and research** purposes.

---

## Training the Model

```bash
python src/train_model.py --real data/True.csv --fake data/Fake.csv --text-col text --outdir outputs
```

This script will:
1. Load both datasets and apply NLP text cleaning (stopwords, stemming, etc.)
2. Create an **80/20 stratified train/test split**
3. Extract **TF-IDF** features (1–2 grams, 50k max features)
4. Train a **PassiveAggressiveClassifier** with calibrated probability output
5. Run **5-fold cross-validation** on the training set
6. Evaluate on the **held-out test set** and save:
   - `outputs/pipeline.joblib`, `outputs/model.joblib`, `outputs/vectorizer.joblib`
   - `outputs/metrics.json`
   - Charts: `confusion_matrix.png`, `roc_curve.png`, `pr_curve.png`

---

## Evaluation & Charts

After training with proper train/test split:

### Key Metrics
| Metric | Value |
|---------|-------|
| Accuracy | 99.75% |
| ROC-AUC | 1.000 |
| CV F1-macro | 0.998 ± 0.002 |
| Precision (FAKE) | 1.000 |
| Recall (FAKE) | 0.995 |

> *These metrics are from a proper held-out test set (400 samples), not from training data.*

---

## How It Works

### Pipeline Overview
1. **Text Cleaning** → Lowercase, remove URLs/emails/HTML, strip non-ASCII, remove numbers & punctuation
2. **NLP Preprocessing** → Remove English stopwords, apply Porter stemming
3. **TF-IDF Vectorization** → Convert words into weighted numerical features (1–2 grams)
4. **PassiveAggressiveClassifier** → Predict probability of "FAKE" label (calibrated)
5. **Thresholding** → If `p(fake) ≥ threshold` → FAKE, else REAL

---

## Running the Streamlit App

### Launch
```bash
python -m streamlit run src/streamlit_app.py
```

Then open: `http://localhost:8501`

### App Features
- 🎨 Premium dark theme with glassmorphism styling
- 📊 Animated confidence bars for REAL vs FAKE probability
- 🔑 Keyword explainability — shows top TF-IDF features driving each prediction
- 📈 Model performance metrics dashboard in sidebar
- ⚙️ Adjustable FAKE detection threshold
- ✅ Color-coded verdict banners with smooth animations

---

## CLI Prediction

```bash
python src/detect_fake_news.py --pipeline outputs/pipeline.joblib --text "Your news text here"
```

Example:
```bash
python src/detect_fake_news.py --pipeline outputs/pipeline.joblib --text "WASHINGTON (Reuters) - The Senate passed a bipartisan bill on Tuesday."
```

Output:
```
Label: REAL | Fake probability: 0.000 | Threshold: 0.50
```

---

## Code Modules

| Module | Purpose |
|---------|----------|
| `text_clean.py` | NLP text preprocessing: stopword removal, Porter stemming, regex cleaning |
| `utils.py` | Ensures output directories exist and handles JSON I/O |
| `train_model.py` | Loads data, cleans text, trains model with proper train/test split |
| `detect_fake_news.py` | CLI script for predicting individual text samples |
| `streamlit_app.py` | Premium Streamlit web app with explainability |

---

## Technologies Used

- **Python 3.10+**
- **scikit-learn** → TF-IDF Vectorizer, PassiveAggressiveClassifier, CalibratedClassifierCV
- **NLTK** → Stopword removal, Porter stemming
- **pandas / numpy** → Data manipulation
- **matplotlib** → Model visualization
- **joblib** → Model persistence
- **Streamlit** → Web interface

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
