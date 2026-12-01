"""
train_indic.py - trains Hindi and/or Gujarati fake news models.

Run (examples):
  python train_indic.py                        (trains both Hindi and Gujarati from Data/hindi.csv & Data/gujarati.csv)
  python train_indic.py hi Data/hindi.csv --text-col text --label-col label
  python train_indic.py gu Data/gujarati.csv --text-col text --label-col label

--fake-label : needed when labels are numbers other than 0=fake, 1=real.
Saves: models/model_<lang>.pkl and models/vectorizer_<lang>.pkl
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion

from indic_utils import NAMES, clean_indic

DEFAULT_DATASETS = {
    "hi": ("Data/hindi.csv", "text", "label"),
    "gu": ("Data/gujarati.csv", "text", "label"),
}


def resolve_labels(raw, fake_label=None):
    """Map dataset labels to our shared convention: 0 = Fake, 1 = Real."""
    s = raw.astype(str).str.strip().str.lower()
    if fake_label is not None:
        return (s != str(fake_label).strip().lower()).astype(int)
    uniq = set(s.unique())
    if uniq <= {"0", "1"}:
        return s.astype(int)
    if uniq <= {"fake", "real", "false", "true"}:
        return s.isin(["real", "true"]).astype(int)
    raise SystemExit(
        f"Labels look like {sorted(uniq)[:6]}. Add --fake-label <value that means fake>."
    )


def augment_with_leads(texts, labels, lead_words=18):
    """Add opening lead/headline snippets to training split so short headlines classify accurately."""
    aug_x = list(texts)
    aug_y = list(labels)
    for t, y in zip(texts, labels):
        words = t.split()
        if len(words) > 25:
            aug_x.append(" ".join(words[:lead_words]))
            aug_y.append(y)
    return aug_x, aug_y


def train_language(lang, csv_path, text_col, label_col, fake_label=None):
    print(f"\n=== Training {NAMES[lang]} ({lang}) from {csv_path} ===", flush=True)
    df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip").dropna(
        subset=[text_col, label_col]
    )
    df["y"] = resolve_labels(df[label_col], fake_label)

    print(f"Cleaning {len(df)} rows...", flush=True)
    df["clean"] = df[text_col].apply(clean_indic)
    df = df[df["clean"].str.split().str.len() >= 5].drop_duplicates(subset="clean")
    print(df["y"].value_counts().rename({0: "fake (0)", 1: "real (1)"}), flush=True)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["clean"], df["y"], test_size=0.2, random_state=42, stratify=df["y"]
    )
    X_te_short = X_te.apply(lambda s: " ".join(s.split()[:14]))

    X_tr_aug, y_tr_aug = augment_with_leads(X_tr, y_tr)

    word_vec = TfidfVectorizer(
        token_pattern=r"\S+",
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        min_df=3,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=25000,
        sublinear_tf=True,
        min_df=5,
    )
    vec = FeatureUnion([("word", word_vec), ("char", char_vec)])

    X_tr_vec = vec.fit_transform(X_tr_aug)
    X_te_vec = vec.transform(X_te)
    X_te_short_vec = vec.transform(X_te_short)

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=2.0, class_weight="balanced"
        ),
        "Naive Bayes": MultinomialNB(alpha=0.3),
    }

    best_name, best_model, best_score = None, None, -1.0
    for name, clf in candidates.items():
        clf.fit(X_tr_vec, y_tr_aug)
        pred_full = clf.predict(X_te_vec)
        pred_short = clf.predict(X_te_short_vec)
        acc_full = accuracy_score(y_te, pred_full)
        f1_full = f1_score(y_te, pred_full)
        acc_short = accuracy_score(y_te, pred_short)
        combined = 0.6 * f1_full + 0.4 * acc_short
        print(
            f"  {name}: full_acc={acc_full:.4f}  F1={f1_full:.4f}  headline14_acc={acc_short:.4f}",
            flush=True,
        )
        if combined > best_score:
            best_name, best_model, best_score = name, clf, combined

    print(f"\nSelected best model: {best_name}", flush=True)
    print(
        classification_report(
            y_te, best_model.predict(X_te_vec), target_names=["Fake", "Real"]
        ),
        flush=True,
    )

    # Leakage check using word n-grams
    w_names = np.array(vec.transformer_list[0][1].get_feature_names_out())
    if hasattr(best_model, "coef_"):
        coef = best_model.coef_[0][: len(w_names)]
    else:
        coef = (best_model.feature_log_prob_[1] - best_model.feature_log_prob_[0])[: len(w_names)]
    print("Top FAKE words:", list(w_names[np.argsort(coef)[:12]]), flush=True)
    print("Top REAL words:", list(w_names[np.argsort(coef)[-12:]]), flush=True)

    os.makedirs("models", exist_ok=True)
    model_path = f"models/model_{lang}.pkl"
    vec_path = f"models/vectorizer_{lang}.pkl"
    joblib.dump(best_model, model_path)
    joblib.dump(vec, vec_path)
    print(f"Saved {model_path} and {vec_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", nargs="?", choices=["hi", "gu"])
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--fake-label", default=None)
    a = ap.parse_args()

    if a.lang is None:
        for lang, (csv_path, tcol, lcol) in DEFAULT_DATASETS.items():
            if not os.path.exists(csv_path):
                raise SystemExit(
                    f"Missing {csv_path}. Run `python prepare_indic_data.py` first."
                )
            train_language(lang, csv_path, tcol, lcol, a.fake_label)
    else:
        csv_path = a.csv or DEFAULT_DATASETS[a.lang][0]
        train_language(a.lang, csv_path, a.text_col, a.label_col, a.fake_label)


if __name__ == "__main__":
    main()
