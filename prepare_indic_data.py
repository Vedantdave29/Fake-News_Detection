"""prepare_indic_data.py - builds clean Data/hindi.csv and Data/gujarati.csv from raw .txt folders."""
import glob
import os
import pandas as pd
from indic_utils import clean_indic_tokens, detect_lang, strip_indic_boilerplate

RAW_SOURCES = {
    "hi": {
        "fake": ["Data/raw_indic/hindi/Hindi_fake_news", "Hindi_fake_news"],
        "real": ["Data/raw_indic/hindi/Hindi_real_news", "Hindi_real_news"],
        "out": "Data/hindi.csv",
    },
    "gu": {
        "fake": ["Data/raw_indic/gujarati/Gujarati_fake_news", "Gujarati_fake_news"],
        "real": ["Data/raw_indic/gujarati/Gujarati_real_news", "Gujarati_real_news"],
        "out": "Data/gujarati.csv",
    },
}


def find_dir(candidates):
    for path in candidates:
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(f"None of the raw directories exist: {candidates}")


def load_folder(folder, label, expected_lang):
    rows = []
    skipped_lang = 0
    skipped_short = 0
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        if os.path.basename(path).startswith("._"):
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        stripped = strip_indic_boilerplate(raw)
        if detect_lang(stripped) != expected_lang:
            skipped_lang += 1
            continue
        cleaned = clean_indic_tokens(stripped)
        if len(cleaned.split()) < 8:
            skipped_short += 1
            continue
        rows.append({"text": stripped.replace("\n", " "), "clean": cleaned, "label": label})
    return rows, skipped_lang, skipped_short


def build_dataset(lang):
    cfg = RAW_SOURCES[lang]
    fake_dir = find_dir(cfg["fake"])
    real_dir = find_dir(cfg["real"])

    fake_rows, f_lang, f_short = load_folder(fake_dir, 0, lang)
    real_rows, r_lang, r_short = load_folder(real_dir, 1, lang)

    df = pd.DataFrame(fake_rows + real_rows)
    before = len(df)
    df = df.drop_duplicates(subset="clean").sample(frac=1, random_state=42).reset_index(drop=True)
    df[["text", "label"]].to_csv(cfg["out"], index=False, encoding="utf-8")

    counts = df["label"].value_counts().to_dict()
    print(
        f"[{lang}] saved {len(df)} rows (deduped from {before}) -> {cfg['out']} | "
        f"fake(0)={counts.get(0, 0)}, real(1)={counts.get(1, 0)} | "
        f"skipped_lang={f_lang + r_lang}, skipped_short={f_short + r_short}"
    )


def main():
    for lang in ("hi", "gu"):
        build_dataset(lang)


if __name__ == "__main__":
    main()
