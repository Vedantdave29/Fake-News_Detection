"""step3_train.py - trains the English fake news model using clean_data.csv + new_data.csv."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from indic_utils import EN_LEAK_WORDS, clean_en

# Load the cleaned ISOT articles and strip source/day-of-week leakage tokens
cd = pd.read_csv("Data/clean_data.csv").dropna()
cd["clean"] = (
    cd["clean"]
    .astype(str)
    .apply(lambda s: " ".join(w for w in s.split() if w not in EN_LEAK_WORDS))
)
cd = cd[cd["clean"].str.split().str.len() >= 5].drop_duplicates(subset="clean")

X_cd_tr, X_cd_te, y_cd_tr, y_cd_te = train_test_split(
    cd["clean"], cd["label"], test_size=0.2, random_state=42, stratify=cd["label"]
)

# Augment training with 15-word opening leads so short headlines classify reliably
leads_x = [" ".join(s.split()[:15]) for s in X_cd_tr if len(s.split()) > 20]
leads_y = [y for s, y in zip(X_cd_tr, y_cd_tr) if len(s.split()) > 20]

X_tr = list(X_cd_tr) + leads_x
y_tr = list(y_cd_tr) + leads_y

# Include recent global & Indian headlines from Data/new_data.csv when available
has_new = os.path.exists("Data/new_data.csv")
if has_new:
    nd = pd.read_csv("Data/new_data.csv").dropna(subset=["text", "label"])
    nd["clean"] = nd["text"].apply(clean_en)
    nd = nd[nd["clean"].str.split().str.len() >= 3].drop_duplicates(subset="clean")
    X_nd_tr, X_nd_te, y_nd_tr, y_nd_te = train_test_split(
        nd["clean"], nd["label"], test_size=0.2, random_state=42, stratify=nd["label"]
    )
    X_tr += list(X_nd_tr) * 3
    y_tr += list(y_nd_tr) * 3

tfidf = TfidfVectorizer(
    max_features=35000, ngram_range=(1, 2), sublinear_tf=True, min_df=3
)
X_train_vec = tfidf.fit_transform(X_tr)
X_cd_te_vec = tfidf.transform(X_cd_te)
X_cd_short_vec = tfidf.transform(X_cd_te.apply(lambda s: " ".join(s.split()[:14])))
X_nd_te_vec = tfidf.transform(X_nd_te) if has_new else None

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=2.0, class_weight="balanced"
    ),
    "Naive Bayes": MultinomialNB(alpha=0.3),
}

best_name, best, best_score = None, None, -1.0
for name, m in models.items():
    m.fit(X_train_vec, y_tr)
    pred_cd = m.predict(X_cd_te_vec)
    pred_short = m.predict(X_cd_short_vec)
    acc_cd = accuracy_score(y_cd_te, pred_cd)
    f1_cd = f1_score(y_cd_te, pred_cd)
    acc_short = accuracy_score(y_cd_te, pred_short)
    msg = f"{name}: full_acc={acc_cd:.4f}  F1={f1_cd:.4f}  headline14_acc={acc_short:.4f}"
    score = 0.5 * f1_cd + 0.5 * acc_short
    if has_new:
        acc_nd = accuracy_score(y_nd_te, m.predict(X_nd_te_vec))
        msg += f"  new_data_acc={acc_nd:.4f}"
        score = 0.4 * f1_cd + 0.3 * acc_short + 0.3 * acc_nd
    print(msg)
    if score > best_score:
        best_name, best, best_score = name, m, score

intercept = best.intercept_[0] if hasattr(best, "intercept_") else best.class_log_prior_[1] - best.class_log_prior_[0]
print(f"\nSelected best English model: {best_name} (intercept={intercept:.4f})")
print(classification_report(y_cd_te, best.predict(X_cd_te_vec), target_names=["Fake", "Real"]))

w = np.array(tfidf.get_feature_names_out())
c = best.coef_[0] if hasattr(best, "coef_") else best.feature_log_prob_[1] - best.feature_log_prob_[0]
print("Top FAKE features:", list(w[np.argsort(c)[:15]]))
print("Top REAL features:", list(w[np.argsort(c)[-15:]]))

os.makedirs("models", exist_ok=True)
joblib.dump(best, "models/model.pkl")
joblib.dump(tfidf, "models/vectorizer.pkl")
print("Saved models/model.pkl and models/vectorizer.pkl")
