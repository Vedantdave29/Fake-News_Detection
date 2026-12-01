# Multilingual Fake News Detection (English, Hindi & Gujarati)

An NLP and Machine Learning web application built with **Python**, **scikit-learn**, **NLTK**, and **Streamlit** to detect whether a news headline or full article reads like real reporting or misinformation across **English**, **Hindi (हिन्दी)**, and **Gujarati (ગુજરાતી)**.

---

## Key Features

- **Automatic Script & Language Routing (`indic_utils.py`)**: Detects Latin (`en`), Devanagari (`hi`), and Gujarati (`gu`) scripts automatically—including Indic headlines containing English acronyms (e.g., `AIIMS`)—with a manual language override in the UI.
- **Matra-Safe Indic Tokenization**: Combines `token_pattern=r"\S+"` word n-grams `(1, 2)` and `char_wb` character n-grams `(2, 4)` in a `FeatureUnion` so Devanagari and Gujarati vowel signs (matras) are never split apart.
- **Anti-Leakage Text Cleaning**:
  - **English (`clean_en`)**: Strips URLs, `(Reuters)` / fact-check tags, weekdays, and source/media leakage tokens (`getty`, `featured`, `via`, `reuters`), followed by NLTK stopword removal and WordNet lemmatization (with an offline fallback).
  - **Hindi & Gujarati (`clean_indic`)**: Applies Unicode NFC normalization, strips zero-width characters, URLs, digits/punctuation, and removes scraped website navigation bars, social-follow footers, missing-field placeholders, and fact-checker labels.
- **Short-Headline Robustness**: Training splits are augmented with 15–18 word opening lead snippets (`augment_with_leads`) so both full articles and short headlines classify accurately.
- **Editorial Streamlit UI (`app.py`)**: Displays a **Real news** / **Fake news** stamp, confidence score, Real vs. Fake probability meter, and low-confidence warnings (`< 75%`).

---

## Datasets

| Language | Dataset / Source | Cleaned Size | Class Balance |
| --- | --- | --- | --- |
| **English** | ISOT (`Data/clean_data.csv`) + RSS & Fact-Checks (`Data/new_data.csv`) | `44,680` articles + `8,028` headlines | ISOT: `23,469` Fake / `21,211` Real<br>Recent: `5,549` Fake / `2,479` Real |
| **Hindi** | Zenodo Multilingual Fake News Corpus (`Data/hindi.csv`) | `15,001` deduplicated articles | `7,440` Fake / `7,561` Real |
| **Gujarati** | Zenodo Multilingual Fake News Corpus (`Data/gujarati.csv`) | `14,751` deduplicated articles | `8,614` Fake / `6,137` Real |

> Note: Large raw/processed dataset files are excluded via `.gitignore` to keep the repository lightweight. Pre-trained models are included in `models/` so the web app runs immediately after cloning.

---

## Model Performance (80/20 Stratified Test Splits)

All three models compare **Logistic Regression** (`class_weight="balanced"`) against **Multinomial Naive Bayes**, selecting **Logistic Regression** across every language:

| Language | Model Files | Full-Article Accuracy | F1 Score | 14-Word Headline Accuracy |
| --- | --- | --- | --- | --- |
| **English** | `models/model.pkl`, `models/vectorizer.pkl` | **97.99%** | `0.9815` | **96.29%** (`81.87%` on `new_data.csv`) |
| **Hindi** | `models/model_hi.pkl`, `models/vectorizer_hi.pkl` | **98.87%** | `0.9888` | **94.37%** |
| **Gujarati** | `models/model_gu.pkl`, `models/vectorizer_gu.pkl` | **99.76%** | `0.9972` | **96.14%** |

---

## Project Structure

```text
├── app.py                   # Multilingual Streamlit web application
├── indic_utils.py           # Language detection + English/Hindi/Gujarati cleaners
├── prepare_indic_data.py    # Cleans raw Hindi & Gujarati .txt folders -> CSVs
├── train_indic.py           # Trains Hindi & Gujarati models (FeatureUnion + LogReg/NB)
├── step-0_collect_data.py   # Collects English RSS news & fact-check headlines
├── add_data.py              # Appends RSS + Google Fact Check API claims to new_data.csv
├── step-1_load.py           # Loads & inspects English Fake.csv / True.csv
├── step-2_clean.py          # Cleans English articles -> Data/clean_data.csv
├── step3_train.py           # Trains English model (clean_data + new_data + leads)
├── models/                  # Saved models & vectorizers (.pkl) for en, hi, gu
├── requirements.txt         # Python dependencies
└── Fake News Detection using NLP.pdf
```

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone <your-repo-url>
cd Fake-News_Detection
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Web App

```bash
streamlit run app.py
```

---

## Retraining Models (Optional)

### English
```bash
python step-2_clean.py
python step3_train.py
```

### Hindi & Gujarati
Place the extracted Zenodo `Hindi_fake_news` / `Hindi_real_news` and `Gujarati_fake_news` / `Gujarati_real_news` folders inside `Data/raw_indic/hindi/` and `Data/raw_indic/gujarati/` (or project root), then run:

```bash
python prepare_indic_data.py
python train_indic.py
```

Or train a single language from any CSV:
```bash
python train_indic.py hi Data/hindi.csv --text-col text --label-col label
python train_indic.py gu Data/gujarati.csv --text-col text --label-col label
```

---

## Limitations

Predictions are based on writing style, phrasing, and n-gram patterns rather than real-time factual verification against external knowledge bases. Results should be treated as credibility indicators alongside trusted news and fact-checking sources.
