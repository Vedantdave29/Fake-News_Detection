"""indic_utils.py - helpers shared by app.py, prepare_indic_data.py, train_indic.py, and step3_train.py (English, Hindi & Gujarati)."""
import functools
import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NAMES = {"en": "English", "hi": "Hindi", "gu": "Gujarati"}

# Source/formatting tokens that cause dataset leakage in English corpora (ISOT / fact-check feeds)
EN_LEAK_WORDS = frozenset(
    {
        "reuters", "getty", "featured", "via", "wire", "image", "pic",
        "twitter", "youtube", "watch", "video", "read", "com", "http", "www",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "edt", "est",
    }
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_ZW_RE = re.compile(r"[\u200b-\u200d\ufeff]")

# Keep Devanagari letters/vowel signs, Gujarati letters/vowel signs, and ASCII letters;
# exclude Devanagari digits (\u0966-\u096F), dandas (\u0964-\u0965), Gujarati digits (\u0AE6-\u0AEF).
_NON_KEEP_RE = re.compile(
    r"[^\u0900-\u0963\u0971-\u097F\u0A80-\u0AE5\u0AF1-\u0AFFa-zA-Z\s]"
)

# Website navigation menus, share-panel strings, missing-field placeholders, and fact-check tags
# found in scraped Hindi/Gujarati corpora that would otherwise cause source/label leakage.
_BOILERPLATE_PATTERNS = [
    r"\(\s*reuters\s*\)\s*-?\s*",
    r"\bfact[\s\-]*check(?:er|ing|org)?\b",
    # Hindi placeholders, nav menus, share widgets & fact-check source tags
    r"शीर्षक\s+उपलब्ध\s+नहीं\s+है",
    r"बॉडी\s+उपलब्ध\s+नहीं\s+है",
    r"हिन्दी\s+(?:ख़|ख़|ख)बरें\s+दुनिया\s+वीडियो\s+देश\s+क्राइम[\s\S]{0,600}?(?:गाय|पाठ|करियर|ऑटोमोबाइल|\n|$)",
    r"शेयर\s*क्लोज\s*पैनल[^\n]*?कॉपी\s*लिंक",
    r"शेयरिंग\s+के\s+बारे\s+में",
    r"छवि\s+स्रोत\s*,?",
    r"छवि\s+कैप्शन\s*,?",
    r"फ़ैक्ट\s*चेक|फैक्ट\s*चेक|फैक्ट\s*चेकिंग",
    r"तथ्य\s*जांच|तथ्य\s*जाँच",
    r"बीबीसी\s*हिन्दी|बीबीसी\s*न्यूज़|बीबीसी",
    r"बूम\s*लाइव|बूम\s*फैक्ट|बूम\s+ने\b|\bबूम\b",
    r"विश्वास\s*न्यूज़|ऑल्ट\s*न्यूज़|अल्ट\s*न्यूज़|न्यूज़चेकर|फैक्टली",
    r"गेटी\s*इमेजेज|रॉयटर्स",
    r"यह\s+भी\s+पढ़ें",
    # Gujarati placeholders, social footers, share widgets & fact-check source tags
    r"શરીર\s+ઉપલબ્ધ\s+નથી",
    r"હક\s+ઉપલબ્ધ\s+નથી|શીર્ષક\s+ઉપલબ્ધ\s+નથી",
    r"સંપાદકોની\s+નોંધ[^\n]*",
    r"પેરા\s+લીઅર\s+એન\s+એસ્પાઓલ[^\n]*",
    r"(?:facebook|youtube|instagram|twitter)\s+પર\s+[^\n]{0,120}?(?:ક્લિક|ફૉલો)\s+કરો\.?",
    r"માટે\s*લિંક\s*પર\s*ક્લિક(?:\s*કરો)?|લિંક\s*પર\s*ક્લિક(?:\s*કરો)?",
    r"શેરે?ક્લોઝ\s*પેનલ[^\n]{0,120}?કોપી\s*લિન્ક",
    r"લેખની\s*માહિતી",
    r"બીબીસી\s*ગુજરાતી|બીબીસી",
    r"ફેક્ટ\s*ચકોર્ગ|ફેક્ટચકોર્ગ|ફેક્ટ\s*ચેક|ફેક્ટ\s*ક્રેસેન્ડો|બૂમ\s*લાઇવ|વિશ્વાસ\s*ન્યૂઝ",
    r"હકીકત\s*તપાસ|વાસ્તવિક\s*રેટિંગ|હકીકતો\s*શેર\s*કરો",
    r"છબિ\s*સ્રોત|ઇમેજ\s*સ્રોત|રાયટર્સ|ગેટી\s*ઇમેજીસ",
    r"વધુ\s+વાંચો|સંપૂર્ણ\s+વાર્તા",
]
_BOILERPLATE_RE = re.compile("|".join(_BOILERPLATE_PATTERNS))


def detect_lang(text):
    """Detect script-based language: 'en', 'hi' (Devanagari), 'gu' (Gujarati), or None."""
    n = {"en": 0, "hi": 0, "gu": 0}
    for ch in str(text):
        o = ord(ch)
        if 0x0900 <= o <= 0x097F:
            n["hi"] += 1
        elif 0x0A80 <= o <= 0x0AFF:
            n["gu"] += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            n["en"] += 1

    total = sum(n.values())
    if total == 0:
        return None

    indic_total = n["hi"] + n["gu"]
    if n["hi"] > 0 and n["gu"] > 0 and max(n["hi"], n["gu"]) / indic_total < 0.8:
        return None

    if n["hi"] >= 3 and n["hi"] > n["gu"] and n["hi"] / total >= 0.4:
        return "hi"
    if n["gu"] >= 3 and n["gu"] > n["hi"] and n["gu"] / total >= 0.4:
        return "gu"
    if n["en"] / total >= 0.7:
        return "en"
    return None


def strip_indic_boilerplate(text):
    """Normalize Unicode and remove URLs and known scraped boilerplate/source tags."""
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = _ZW_RE.sub("", t)
    t = _URL_RE.sub(" ", t)
    t = _BOILERPLATE_RE.sub(" ", t)
    t = re.sub(r"[ \t\r]+", " ", t)
    return re.sub(r"\n+", "\n", t).strip()


def clean_indic_tokens(stripped_text):
    """Clean already-stripped Hindi/Gujarati text into space-joined tokens (>1 char)."""
    t = _NON_KEEP_RE.sub(" ", stripped_text.lower())
    return " ".join(w for w in t.split() if len(w) > 1)


def clean_indic(text):
    """Clean Hindi/Gujarati text: strip boilerplate/links/digits/punctuation, keep words > 1 char."""
    return clean_indic_tokens(strip_indic_boilerplate(text))


@functools.lru_cache(maxsize=1)
def _english_nlp():
    """Load NLTK English stopwords and lemmatizer with offline fallback."""
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        try:
            stop_words = set(stopwords.words("english"))
        except LookupError:
            stop_words = set(ENGLISH_STOP_WORDS)

    lemm = WordNetLemmatizer()
    try:
        lemm.lemmatize("news")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        try:
            lemm.lemmatize("news")
        except LookupError:
            lemm = None

    return stop_words | EN_LEAK_WORDS, lemm


def clean_en(text):
    """Clean English news text: strip Reuters/fact-check tags, URLs, leakage tokens, and lemmatize."""
    stop_words, lemm = _english_nlp()
    t = re.sub(r"^.*?\(Reuters\)\s*-?\s*", "", str(text))
    t = _URL_RE.sub(" ", t.lower())
    t = re.sub(r"\bfact[\s\-]*check(?:er|ing|org)?\b", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(
        (lemm.lemmatize(w) if lemm is not None else w)
        for w in t.split()
        if w not in stop_words and len(w) > 2
    )
