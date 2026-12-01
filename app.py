import os
from datetime import datetime

import joblib
import streamlit as st

from indic_utils import NAMES, clean_en, clean_indic, detect_lang

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

MODEL_PATHS = {
    "en": ("models/model.pkl", "models/vectorizer.pkl"),
    "hi": ("models/model_hi.pkl", "models/vectorizer_hi.pkl"),
    "gu": ("models/model_gu.pkl", "models/vectorizer_gu.pkl"),
}

LANG_OPTIONS = {
    "Auto-detect": None,
    "English": "en",
    "Hindi (हिन्दी)": "hi",
    "Gujarati (ગુજરાતી)": "gu",
}


# ============================================================
#  BACKEND / PREDICTION LOGIC
# ============================================================
@st.cache_resource
def load_model(lang):
    model_path, vec_path = MODEL_PATHS[lang]
    if not (os.path.exists(model_path) and os.path.exists(vec_path)):
        return None, None
    return joblib.load(model_path), joblib.load(vec_path)


def clean_for_lang(text, lang):
    return clean_en(text) if lang == "en" else clean_indic(text)


# ============================================================
#  UI ONLY
# ============================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Newsreader:ital,wght@0,400;0,500;1,400&family=Noto+Sans+Devanagari:wght@400;500;700&family=Noto+Sans+Gujarati:wght@400;500;700&display=swap');
:root{--paper:#F2F4F7;--ink:#101418;--muted:#5B6572;--line:#D5DAE1;--blue:#1F3DDB;--real:#0F7B4F;--fake:#C42B2B}
html{scroll-behavior:smooth}
.stApp{background:var(--paper);color:var(--ink);font-family:'Newsreader','Noto Sans Devanagari','Noto Sans Gujarati',Georgia,serif;font-size:1.08rem}
header[data-testid="stHeader"],#MainMenu,footer{display:none}
.block-container{max-width:800px;padding-top:1.2rem;padding-bottom:4rem}
.mast{display:flex;justify-content:space-between;align-items:baseline;padding-bottom:14px;border-bottom:2px solid var(--ink);margin-bottom:56px}
.mast b{font-family:'Bricolage Grotesque',sans-serif;font-size:1.25rem;font-weight:800;letter-spacing:-.01em}
.mast a{font-family:'Bricolage Grotesque',sans-serif;font-size:.95rem;color:var(--muted);text-decoration:none;margin-left:22px}
.mast a:hover{color:var(--blue);text-decoration:underline;text-underline-offset:4px}
h1.big{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:3.1rem;line-height:1.05;letter-spacing:-.03em;margin:0 0 16px;max-width:650px}
p.lede{color:var(--muted);font-size:1.2rem;line-height:1.55;max-width:580px;margin:0 0 24px}
.lang-pills{font-family:'Bricolage Grotesque',sans-serif;font-size:.88rem;color:var(--muted);margin-bottom:14px}
.lang-pills span{display:inline-block;background:#fff;border:1px solid var(--line);border-radius:999px;padding:2px 11px;margin-right:6px;color:var(--ink)}
div[data-baseweb="textarea"],div[data-baseweb="textarea"]>div{background:#fff!important;border-radius:6px!important}
div[data-baseweb="textarea"]{border:1.5px solid var(--line)!important;transition:border-color .15s}
div[data-baseweb="textarea"]:focus-within{border-color:var(--ink)!important}
textarea{font-family:'Newsreader','Noto Sans Devanagari','Noto Sans Gujarati',Georgia,serif!important;font-size:1.15rem!important;line-height:1.6!important;color:var(--ink)!important}
textarea::placeholder{color:#8A94A3!important;font-style:italic}
.stTextArea label{display:none}
.stRadio>label{font-family:'Bricolage Grotesque',sans-serif!important;font-size:.92rem!important;color:var(--muted)!important;font-weight:700!important}
.stButton>button{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;border-radius:6px;padding:.55rem 1.5rem;transition:background .15s}
.stButton>button[kind="primary"]{background:var(--ink);color:#fff;border:1.5px solid var(--ink)}
.stButton>button[kind="primary"]:hover{background:var(--blue);border-color:var(--blue);color:#fff}
.stButton>button[kind="secondary"]{background:transparent;color:var(--muted);border:none;text-decoration:underline;text-underline-offset:4px}
.stButton>button[kind="secondary"]:hover{color:var(--ink)}
.stButton>button:focus-visible{outline:3px solid var(--blue);outline-offset:2px}
.verdict{margin-top:34px;padding:26px 28px;background:#fff;border:1.5px solid var(--line);border-left:8px solid var(--c);border-radius:6px}
.verdict-top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}
.lang-tag{font-family:'Bricolage Grotesque',sans-serif;font-size:.85rem;font-weight:700;color:var(--muted);background:var(--paper);border:1px solid var(--line);border-radius:999px;padding:4px 12px}
.stamp{display:inline-block;font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:2.3rem;letter-spacing:-.02em;
 color:var(--c);border:3px solid var(--c);border-radius:4px;padding:2px 16px;transform:rotate(-2deg);animation:stamp .35s cubic-bezier(.3,1.6,.5,1)}
@keyframes stamp{from{transform:rotate(-2deg) scale(1.35);opacity:0}}
.verdict p{margin:18px 0 14px;font-size:1.15rem}
.meter{display:flex;height:12px;border-radius:2px;overflow:hidden;background:var(--line)}
.meter i{display:block}
.legend{display:flex;justify-content:space-between;font-family:'Bricolage Grotesque',sans-serif;font-size:.9rem;margin-top:6px;color:var(--muted)}
.fine{margin-top:16px;font-size:.95rem;color:var(--muted);font-style:italic}
h2.sec{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:1.6rem;letter-spacing:-.02em;margin:70px 0 18px}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:28px}
.steps div{border-top:2px solid var(--ink);padding-top:12px}
.steps b{font-family:'Bricolage Grotesque',sans-serif;font-size:1.05rem}
.steps span{display:block;color:var(--muted);margin-top:6px;line-height:1.5;font-size:1rem}
.about{max-width:600px;line-height:1.7}
.foot{margin-top:60px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:.9rem}
@media(max-width:700px){h1.big{font-size:2.2rem}.steps{grid-template-columns:1fr}.mast a{margin-left:12px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="mast"><b>Fake News Detector</b><span><a href="#how">How it works</a><a href="#about">About</a></span></div>'
    '<h1 class="big">Check a headline before you share it.</h1>'
    '<p class="lede">Paste a headline or a full article in English, Hindi, or Gujarati. The model detects the language and tells you whether it reads like real reporting or fake news.</p>'
    '<div class="lang-pills">Supported: <span>English</span><span>हिन्दी (Hindi)</span><span>ગુજરાતી (Gujarati)</span></div>',
    unsafe_allow_html=True,
)


def clear_text():
    st.session_state["news"] = ""


selected_label = st.radio(
    "Language",
    list(LANG_OPTIONS.keys()),
    horizontal=True,
    key="lang_choice",
)

text = st.text_area(
    "News text",
    key="news",
    height=230,
    max_chars=50000,
    placeholder="Paste a headline or article in English, हिन्दी, or ગુજરાતી...",
    label_visibility="collapsed",
)
c1, c2, _ = st.columns([1.4, 1, 4])
check = c1.button("Check this news", type="primary")
c2.button("Clear", on_click=clear_text)

# ============================================================
#  PREDICTION + RESULT DISPLAY
# ============================================================
if check:
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        chosen_lang = LANG_OPTIONS[selected_label]
        lang = chosen_lang or detect_lang(text)
        lang_mode = "selected" if chosen_lang else "auto-detected"

        if lang is None:
            st.warning(
                "Could not detect English, Hindi, or Gujarati script. "
                "Please paste news in one of those languages or select the language manually above."
            )
        else:
            model, tfidf = load_model(lang)
            if model is None or tfidf is None:
                st.error(
                    f"The {NAMES[lang]} model files (`{MODEL_PATHS[lang][0]}` and `{MODEL_PATHS[lang][1]}`) were not found. "
                    "Please train the model first."
                )
            else:
                cleaned = clean_for_lang(text, lang)
                if not cleaned:
                    st.warning(
                        "Not enough meaningful words left after cleaning. Please paste a longer headline or article."
                    )
                else:
                    with st.spinner(f"Reading the {NAMES[lang]} text..."):
                        vec = tfidf.transform([cleaned])
                        pred = model.predict(vec)[0]
                        prob = model.predict_proba(vec)[0]
                    real = pred == 1
                    conf = (prob[1] if real else prob[0]) * 100
                    color = "#0F7B4F" if real else "#C42B2B"
                    word = "real" if real else "fake"
                    unsure = (
                        '<div class="fine">The model is not very sure about this one. Check it against a source you trust.</div>'
                        if conf < 75
                        else ""
                    )
                    st.markdown(
                        f'<div class="verdict" style="--c:{color}">'
                        f'<div class="verdict-top"><span class="stamp">{"Real news" if real else "Fake news"}</span>'
                        f'<span class="lang-tag">{NAMES[lang]} &middot; {lang_mode}</span></div>'
                        f'<p>The {NAMES[lang]} model is <b>{conf:.1f}%</b> sure this reads like {word} news.</p>'
                        f'<div class="meter"><i style="width:{prob[1]*100:.1f}%;background:#0F7B4F"></i><i style="width:{prob[0]*100:.1f}%;background:#C42B2B"></i></div>'
                        f'<div class="legend"><span>Real {prob[1]*100:.1f}%</span><span>Fake {prob[0]*100:.1f}%</span></div>{unsure}'
                        f'<div class="fine">This is a prediction based on writing style. Please verify with trusted sources.</div></div>',
                        unsafe_allow_html=True,
                    )

st.markdown(
    '<div id="how"></div><h2 class="sec">How it works</h2>'
    '<div class="steps"><div><b>1. Paste</b><span>Drop in a headline or full article in English, Hindi, or Gujarati.</span></div>'
    '<div><b>2. Read</b><span>The script is detected, cleaned, and routed to that language\'s trained model.</span></div>'
    '<div><b>3. Verdict</b><span>You get real or fake, and how sure the model is.</span></div></div>'
    '<div id="about"></div><h2 class="sec">About</h2>'
    '<p class="about">Fake News Detector is a multilingual machine learning application that estimates whether a news headline or article '
    'in English, Hindi, or Gujarati resembles genuine reporting or misinformation.</p>'
    '<p class="about"><b>How it works.</b> After detecting the script (or using your manual selection), English text is cleaned with NLTK '
    'stopword removal and lemmatization, while Hindi and Gujarati text undergo script-aware normalization and boilerplate stripping. '
    'Cleaned text is converted into TF-IDF word and character n-gram features and scored by a classifier trained on labelled real and fake news.</p>'
    '<p class="about"><b>Limitations.</b> The model evaluates writing style and word patterns, not factual accuracy, and it performs best on '
    'news similar to its training data. A well-written false story may be classified as real, and a genuine story written in an emotional tone '
    'may be flagged as fake. Results are indicators, not proof, and important claims should always be verified with trusted sources or '
    'fact-checking organisations.</p>'
    '<p class="about"><b>Built with</b> Python, scikit-learn, NLTK and Streamlit.</p>'
    f'<div class="foot">&copy; {datetime.now().year} Fake News Detector. All rights reserved. '
    'Predictions are for guidance only and are not proof.</div>',
    unsafe_allow_html=True,
)
