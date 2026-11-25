"""
add_data.py  -  adds NEW data to your existing dataset (data/new_data.csv)

Run:   python add_data.py                 (real news from RSS + fact-check data)
       python add_data.py extra.csv       (also import your own CSV with "text" and "label" columns)

Needs:  pip install pandas requests feedparser
Optional: set FACTCHECK_API_KEY to also add fake/true claims from 2024 onwards.
"""
import os, re, sys, time, shutil
from datetime import datetime
import pandas as pd

DB = "data/new_data.csv"                 # your existing dataset
START = "2024-01-01"                     # fact-checks older than this are ignored
TODAY = datetime.now().strftime("%Y-%m-%d")

# Trusted news feeds -> REAL news (label 1). If a feed shows 0 items, replace its link.
REAL_FEEDS = {
    "The Hindu": "https://www.thehindu.com/news/national/feeder/default.rss",
    "Hindustan Times": "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml",
    "Times of India": "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
    "Indian Express": "https://indianexpress.com/section/india/feed/",
    "NDTV": "https://feeds.feedburner.com/ndtvnews-top-stories",
    "ThePrint": "https://theprint.in/feed/",
    "BBC": "http://feeds.bbci.co.uk/news/world/rss.xml",
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
    "The Guardian": "https://www.theguardian.com/world/rss",
    "NPR": "https://feeds.npr.org/1001/rss.xml",
    "DW": "https://rss.dw.com/rdf/rss-en-all",
    "Sky News": "https://feeds.skynews.com/feeds/rss/world.xml",
}
# Fact-checkers -> used with the Google Fact Check API
FACT_SITES = ["altnews.in", "boomlive.in", "factly.in", "newschecker.in",
              "snopes.com", "politifact.com", "factcheck.org", "fullfact.org"]

# ---------- helpers ----------
def label_of(rating):
    """Turn a rating like 'Mostly false' into 0 (fake), 1 (true) or None (skip)."""
    r = rating.lower()
    if any(w in r for w in ("mostly", "partly", "half", "mixture", "unproven")): return None
    if any(w in r for w in ("false", "fake", "misleading", "incorrect", "hoax",
                            "fabricated", "pants on fire", "not true", "satire", "manipulated")): return 0
    if any(w in r for w in ("true", "correct", "accurate")): return 1
    return None

def row(text, label, source, date):
    return {"text": str(text).strip(), "label": label, "source": source, "date": date}

# ---------- 1. real news from RSS ----------
def collect_rss():
    import feedparser
    rows = []
    for name, url in REAL_FEEDS.items():
        try:
            entries = feedparser.parse(url).entries
        except Exception:
            entries = []
        print(f"  {name}: {len(entries)} items")
        for e in entries:
            rows.append(row(e.get("title", ""), 1, name, TODAY))
    return rows

# ---------- 2. fake/true claims from the Fact Check API ----------
def collect_factcheck():
    import requests
    key = os.environ.get("FACTCHECK_API_KEY")
    if not key:
        print("  FACTCHECK_API_KEY not set, skipping fact-check data (no fake news added).")
        return []
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    rows = []
    for site in FACT_SITES:
        token = None
        for _ in range(30):
            p = {"key": key, "reviewPublisherSiteFilter": site, "maxAgeDays": 1100,
                 "pageSize": 50, "languageCode": "en"}
            if token: p["pageToken"] = token
            r = requests.get(url, params=p, timeout=30)
            if r.status_code != 200:
                print(f"  {site}: error {r.status_code}"); break
            data = r.json()
            for c in data.get("claims", []):
                for rev in c.get("claimReview", []):
                    date = rev.get("reviewDate", "")[:10]
                    lab = label_of(rev.get("textualRating", ""))
                    if c.get("text") and date >= START and lab is not None:
                        rows.append(row(c["text"], lab, site, date))
            token = data.get("nextPageToken")
            if not token: break
            time.sleep(0.5)
        print(f"  {site}: total rows so far {len(rows)}")
    return rows

# ---------- 3. your own CSV (needs "text" and "label" columns) ----------
def load_csv(path):
    d = pd.read_csv(path)
    if not {"text", "label"} <= set(d.columns):
        print(f"  {path}: needs 'text' and 'label' columns, skipped."); return []
    return [row(t, l, "imported", "") for t, l in zip(d["text"], d["label"])]

# ---------- merge into the existing dataset ----------
def merge(new_rows, db=DB):
    new = pd.DataFrame(new_rows, columns=["text", "label", "source", "date"])
    new = new[new["label"].isin([0, 1]) & (new["text"].str.split().str.len() >= 4)]
    old = pd.read_csv(db) if os.path.exists(db) else pd.DataFrame(columns=new.columns)
    if len(old):                                           # backup before changing anything
        shutil.copy(db, db.replace(".csv", f"_backup_{TODAY}.csv"))
    both = pd.concat([old, new], ignore_index=True)
    both["label"] = both["label"].astype(int)
    both["_k"] = both["text"].str.lower().str.strip()
    both = both.drop_duplicates(subset="_k").drop(columns="_k")
    os.makedirs(os.path.dirname(db) or ".", exist_ok=True)
    both.to_csv(db, index=False)
    return len(old), len(both), both

def main():
    rows = []
    print("Collecting real news (RSS)...");  rows += collect_rss()
    print("Collecting fact-check data...");  rows += collect_factcheck()
    for path in sys.argv[1:]:
        print(f"Importing {path}..."); rows += load_csv(path)
    before, after, df = merge(rows)
    print(f"\nRows before: {before} | after: {after} | added: {after - before}")
    print(df["label"].value_counts().rename({0: "fake (0)", 1: "real (1)"}))
    if df["label"].nunique() < 2 or df["label"].value_counts().min() < 0.3 * len(df):
        print("Warning: the classes are unbalanced. Balance them before training.")

if __name__ == "__main__":
    main()