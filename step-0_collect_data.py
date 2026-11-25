import feedparser, pandas as pd, re

# REAL news (label 1)
real_feeds = {
    # Indian
    "The Hindu":        "https://www.thehindu.com/news/national/feeder/default.rss",
    "Hindustan Times":  "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml",
    "Times of India":   "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
    "Indian Express":   "https://indianexpress.com/section/india/feed/",
    "NDTV":             "https://feeds.feedburner.com/ndtvnews-top-stories",
    "India Today":      "https://www.indiatoday.in/rss/1206514",
    "Economic Times":   "https://economictimes.indiatimes.com/rssfeedstopstories.cms",
    "ThePrint":         "https://theprint.in/feed/",
    # International
    "BBC":              "http://feeds.bbci.co.uk/news/world/rss.xml",
    "Al Jazeera":       "https://www.aljazeera.com/xml/rss/all.xml",
    "The Guardian":     "https://www.theguardian.com/world/rss",
    "NPR":              "https://feeds.npr.org/1001/rss.xml",
    "NY Times":         "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    "DW":               "https://rss.dw.com/rdf/rss-en-all",
    "France 24":        "https://www.france24.com/en/rss",
    "Sky News":         "https://feeds.skynews.com/feeds/rss/world.xml",
}

# FAKE claims from fact-checkers (label 0)
fake_feeds = {
    # Indian
    "Alt News":         "https://www.altnews.in/feed/",
    "BOOM":             "https://www.boomlive.in/feed",
    "Factly":           "https://factly.in/feed/",
    "Newschecker":      "https://newschecker.in/feed",
    "Vishvas News":     "https://www.vishvasnews.com/english/feed/",
    # International
    "Snopes":           "https://www.snopes.com/feed/",
    "PolitiFact":       "https://www.politifact.com/rss/all/",
    "FactCheck.org":    "https://www.factcheck.org/feed/",
    "Full Fact":        "https://fullfact.org/feed/all/",
}

def collect(feeds, label):
    rows = []
    for name, url in feeds.items():
        try:
            entries = feedparser.parse(url).entries
        except Exception:
            entries = []
        print(f"{name}: {len(entries)} items")        # 0 = broken feed, skip or fix
        for e in entries:
            title = e.get("title", "")
            # remove "Fact Check" labels so the model can't cheat on them
            title = re.sub(r"(?i)(boom\s*)?fact[\s-]*check\s*[:\-|]?", "", title).strip()
            if len(title.split()) >= 4:               # skip very short titles
                rows.append({"text": title, "label": label, "source": name})
    return rows

df = pd.DataFrame(collect(real_feeds, 1) + collect(fake_feeds, 0))

# Append to the existing file, so each run adds more data
try:
    df = pd.concat([pd.read_csv("data/new_data.csv"), df])
except FileNotFoundError:
    pass

df = df.drop_duplicates(subset="text")
df.to_csv("data/new_data.csv", index=False)
print(df["label"].value_counts())