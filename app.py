import streamlit as st, joblib, re, nltk
from datetime import datetime
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# ============================================================
#  BACKEND / PREDICTION LOGIC  (unchanged from the original app)
# ============================================================
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

model = joblib.load("models/model.pkl")
tfidf = joblib.load("models/vectorizer.pkl")
stop_words = set(stopwords.words("english"))
lemm = WordNetLemmatizer()

def clean(t):
    t = re.sub(r"^.*?\(Reuters\)\s*-?\s*", "", str(t))
    t = re.sub(r"http\S+|www\S+", "", t.lower())
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(lemm.lemmatize(w) for w in t.split()
                    if w not in stop_words and len(w) > 2)

# ============================================================
#  UI ONLY
# ============================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Newsreader:ital,wght@0,400;0,500;1,400&display=swap');
:root{--paper:#F2F4F7;--ink:#101418;--muted:#5B6572;--line:#D5DAE1;--blue:#1F3DDB;--real:#0F7B4F;--fake:#C42B2B}
html{scroll-behavior:smooth}
.stApp{background:var(--paper);color:var(--ink);font-family:'Newsreader',Georgia,serif;font-size:1.08rem}
header[data-testid="stHeader"],#MainMenu,footer{display:none}
.block-container{max-width:800px;padding-top:1.2rem;padding-bottom:4rem}
.mast{display:flex;justify-content:space-between;align-items:baseline;padding-bottom:14px;border-bottom:2px solid var(--ink);margin-bottom:56px}
.mast b{font-family:'Bricolage Grotesque',sans-serif;font-size:1.25rem;font-weight:800;letter-spacing:-.01em}
.mast a{font-family:'Bricolage Grotesque',sans-serif;font-size:.95rem;color:var(--muted);text-decoration:none;margin-left:22px}
.mast a:hover{color:var(--blue);text-decoration:underline;text-underline-offset:4px}
h1.big{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:3.1rem;line-height:1.05;letter-spacing:-.03em;margin:0 0 16px;max-width:620px}
p.lede{color:var(--muted);font-size:1.2rem;line-height:1.55;max-width:560px;margin:0 0 30px}
div[data-baseweb="textarea"],div[data-baseweb="textarea"]>div{background:#fff!important;border-radius:6px!important}
div[data-baseweb="textarea"]{border:1.5px solid var(--line)!important;transition:border-color .15s}
div[data-baseweb="textarea"]:focus-within{border-color:var(--ink)!important}
textarea{font-family:'Newsreader',Georgia,serif!important;font-size:1.15rem!important;line-height:1.6!important;color:var(--ink)!important}
textarea::placeholder{color:#8A94A3!important;font-style:italic}
.stTextArea label{display:none}
.stButton>button{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;border-radius:6px;padding:.55rem 1.5rem;transition:background .15s}
.stButton>button[kind="primary"]{background:var(--ink);color:#fff;border:1.5px solid var(--ink)}
.stButton>button[kind="primary"]:hover{background:var(--blue);border-color:var(--blue);color:#fff}
.stButton>button[kind="secondary"]{background:transparent;color:var(--muted);border:none;text-decoration:underline;text-underline-offset:4px}
.stButton>button[kind="secondary"]:hover{color:var(--ink)}
.stButton>button:focus-visible{outline:3px solid var(--blue);outline-offset:2px}
.verdict{margin-top:34px;padding:26px 28px;background:#fff;border:1.5px solid var(--line);border-left:8px solid var(--c);border-radius:6px}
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
    '<p class="lede">Paste a headline or a full article. The model reads the writing and tells you whether it looks like real reporting or fake news.</p>',
    unsafe_allow_html=True)

def clear_text():
    st.session_state["news"] = ""

text = st.text_area("News text", key="news", height=230, max_chars=50000,
                    placeholder="Paste a headline or article here...",
                    label_visibility="collapsed")
c1, c2, _ = st.columns([1.4, 1, 4])
check = c1.button("Check this news", type="primary")
c2.button("Clear", on_click=clear_text)

# ============================================================
#  PREDICTION (same logic as before) + result display
# ============================================================
if check:
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Reading the text..."):
            vec = tfidf.transform([clean(text)])
            pred = model.predict(vec)[0]
            prob = model.predict_proba(vec)[0]
        real = pred == 1
        conf = (prob[1] if real else prob[0]) * 100
        color = "#0F7B4F" if real else "#C42B2B"
        word = "real" if real else "fake"
        unsure = '<div class="fine">The model is not very sure about this one. Check it against a source you trust.</div>' if conf < 75 else ""
        st.markdown(
            f'<div class="verdict" style="--c:{color}"><span class="stamp">{"Real news" if real else "Fake news"}</span>'
            f'<p>The model is <b>{conf:.1f}%</b> sure this reads like {word} news.</p>'
            f'<div class="meter"><i style="width:{prob[1]*100:.1f}%;background:#0F7B4F"></i><i style="width:{prob[0]*100:.1f}%;background:#C42B2B"></i></div>'
            f'<div class="legend"><span>Real {prob[1]*100:.1f}%</span><span>Fake {prob[0]*100:.1f}%</span></div>{unsure}'
            f'<div class="fine">This is a prediction based on writing style. Please verify with trusted sources.</div></div>',
            unsafe_allow_html=True)

st.markdown(
    '<div id="how"></div><h2 class="sec">How it works</h2>'
    '<div class="steps"><div><b>1. Paste</b><span>Drop in a headline or the whole article.</span></div>'
    '<div><b>2. Read</b><span>The text is cleaned and the model looks at its word patterns.</span></div>'
    '<div><b>3. Verdict</b><span>You get real or fake, and how sure the model is.</span></div></div>'
    '<div id="about"></div><h2 class="sec">About</h2>'
    '<p class="about">Fake News Detector is a machine learning application that estimates whether a news headline or article '
    'resembles genuine reporting or misinformation. It aims to make automated credibility checks quick and easy for anyone to try.</p>'
    '<p class="about"><b>How it works.</b> The submitted text is cleaned using Natural Language Processing: links, punctuation and common '
    'stop words are removed and words are reduced to their base form. The cleaned text is converted into numerical features with TF-IDF, '
    'and a Logistic Regression classifier trained on labelled real and fake news articles produces the prediction and a confidence score.</p>'
    '<p class="about"><b>Limitations.</b> The model evaluates writing style and word patterns, not factual accuracy, and it performs best on '
    'news similar to its training data. A well-written false story may be classified as real, and a genuine story written in an emotional tone '
    'may be flagged as fake. Results are indicators, not proof, and important claims should always be verified with trusted sources or '
    'fact-checking organisations.</p>'
    '<p class="about"><b>Built with</b> Python, scikit-learn, NLTK and Streamlit.</p>'
    f'<div class="foot">&copy; {datetime.now().year} Fake News Detector. All rights reserved. '
    'Predictions are for guidance only and are not proof.</div>',
    unsafe_allow_html=True)
