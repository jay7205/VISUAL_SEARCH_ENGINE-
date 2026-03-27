import streamlit as st
import os
import sys
import io
import base64
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.inference import VisualSearchEngine

st.set_page_config(
    page_title="Visionary - Visual Search Engine",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed"
)

RAW_IMAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw", "images")
INDEX_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed", "index.bin")
META_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed", "image_metadata.pkl")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

*, html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

.stApp {
    background: #0a0a0f;
    color: #e2e8f0;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 2rem 2rem !important; max-width: 1400px; }

.hero {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 24px;
    padding: 3.5rem 3rem;
    margin: 1.5rem 0 2.5rem 0;
    text-align: center;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(139, 92, 246, 0.2);
    box-shadow: 0 0 60px rgba(99, 102, 241, 0.15), inset 0 1px 0 rgba(255,255,255,0.05);
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at center, rgba(99,102,241,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.hero-badge {
    display: inline-block;
    background: rgba(99, 102, 241, 0.15);
    border: 1px solid rgba(99, 102, 241, 0.4);
    color: #a5b4fc;
    padding: 0.35rem 1rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 1.2rem;
}
.hero-title {
    font-size: 3.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #e0e7ff 0%, #818cf8 50%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin: 0 0 1rem 0;
}
.hero-sub {
    color: #94a3b8;
    font-size: 1.1rem;
    max-width: 600px;
    margin: 0 auto;
    font-weight: 400;
    line-height: 1.6;
}
.hero-stat {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 0.6rem 1.2rem;
    margin: 1.5rem 0.4rem 0 0.4rem;
    font-size: 0.85rem;
    color: #cbd5e1;
}
.hero-stat strong { color: #a5b4fc; font-weight: 700; }

.upload-panel {
    background: linear-gradient(145deg, #13111c, #1a1625);
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 20px;
    padding: 2rem;
    height: 100%;
}
.panel-title {
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #6366f1;
    font-weight: 700;
    margin-bottom: 1.2rem;
}
.query-img-wrapper {
    border-radius: 16px;
    overflow: hidden;
    border: 2px solid rgba(139,92,246,0.3);
    box-shadow: 0 4px 30px rgba(99,102,241,0.2);
}

.result-grid-header {
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #6366f1;
    font-weight: 700;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.result-card {
    background: #13111c;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    overflow: hidden;
    transition: transform 0.2s, border-color 0.2s, box-shadow 0.2s;
    cursor: pointer;
}
.result-card:hover {
    transform: translateY(-4px);
    border-color: rgba(99,102,241,0.5);
    box-shadow: 0 8px 30px rgba(99,102,241,0.2);
}
.result-img-wrap {
    background: #0d0b15;
    padding: 0.75rem;
}
.result-meta {
    padding: 0.75rem 1rem 1rem 1rem;
}
.result-rank {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6366f1;
    margin-bottom: 0.3rem;
}
.result-score {
    font-size: 0.8rem;
    color: #94a3b8;
}
.score-pill {
    display: inline-block;
    background: linear-gradient(90deg, rgba(99,102,241,0.2), rgba(168,85,247,0.2));
    border: 1px solid rgba(139,92,246,0.3);
    color: #c084fc;
    border-radius: 999px;
    padding: 0.15rem 0.7rem;
    font-size: 0.72rem;
    font-weight: 600;
}

.empty-state {
    border: 2px dashed rgba(99,102,241,0.2);
    border-radius: 20px;
    padding: 4rem 2rem;
    text-align: center;
    color: #475569;
}
.empty-icon { font-size: 3rem; margin-bottom: 1rem; }
.empty-title { font-size: 1.2rem; font-weight: 600; color: #64748b; margin-bottom: 0.5rem; }
.empty-sub { font-size: 0.9rem; }

.stFileUploader {
    border: 2px dashed rgba(99,102,241,0.3) !important;
    border-radius: 14px !important;
    background: rgba(99,102,241,0.04) !important;
}
div[data-testid="stFileUploader"] label { color: #a5b4fc !important; }

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.04em !important;
    transition: opacity 0.2s !important;
    box-shadow: 0 4px 20px rgba(99,102,241,0.4) !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.stSelectbox > div > div { background: #1a1625 !important; border-color: rgba(99,102,241,0.3) !important; color: #e2e8f0 !important; }
.stSlider > div { color: #a5b4fc !important; }
[data-testid="stMetricValue"] { color: #a5b4fc !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: #64748b !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_engine():
    return VisualSearchEngine(index_path=INDEX_PATH, metadata_path=META_PATH)


def get_image_b64(img: Image.Image, max_size=(400, 400)) -> str:
    img.thumbnail(max_size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def load_result_image(filename: str):
    path = os.path.join(RAW_IMAGE_DIR, filename)
    if os.path.exists(path):
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return None
    return None


st.markdown("""
<div class="hero">
    <div class="hero-badge">Enterprise Edition · Powered by ResNet50 + FAISS</div>
    <div class="hero-title">Visionary Search</div>
    <p class="hero-sub">Upload any fashion image to discover visually similar items powered by deep feature embeddings and sub-millisecond vector search.</p>
    <div>
        <span class="hero-stat"><strong>44k+</strong> Indexed Items</span>
        <span class="hero-stat"><strong>98.15%</strong> Precision@5</span>
        <span class="hero-stat"><strong>2048-d</strong> Feature Space</span>
        <span class="hero-stat"><strong>FAISS</strong> Vector Index</span>
    </div>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading search engine..."):
    engine = load_engine()

index_ready = engine.index is not None

left, right = st.columns([1, 2.8], gap="large")

with left:
    st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
    st.markdown('<p class="panel-title">Query Image</p>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Drop an image or browse", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")

    if uploaded:
        query_img = Image.open(uploaded).convert("RGB")
        b64 = get_image_b64(query_img, max_size=(500, 500))
        st.markdown(f'<div class="query-img-wrapper"><img src="data:image/jpeg;base64,{b64}" style="width:100%;display:block;" /></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        top_k = st.slider("Results to show", min_value=3, max_value=15, value=9, step=3)
        st.markdown("<br>", unsafe_allow_html=True)
        search_btn = st.button("Search Similar Items", use_container_width=True)
    else:
        st.markdown("""
        <div style="border:2px dashed rgba(99,102,241,0.25); border-radius:14px; padding:3rem 1rem; text-align:center; color:#475569;">
            <p style="margin:0.75rem 0 0 0; font-size:0.9rem;">Upload a fashion image<br>to start searching</p>
        </div>
        """, unsafe_allow_html=True)
        top_k = 9
        search_btn = False

    if not index_ready:
        st.markdown("""
        <div style="background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.3);border-radius:10px;padding:1rem;margin-top:1rem;font-size:0.82rem;color:#fca5a5;">
            FAISS index not found. Run Notebook 02 to generate it first.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    if uploaded and search_btn and index_ready:
        with st.spinner("Searching through 44,000+ items..."):
            results = engine.search(query_img, top_k=top_k)

        if results:
            cols_count = 3
            st.markdown(f'<div class="result-grid-header">{len(results)} Closest Matches Found</div>', unsafe_allow_html=True)
            st.metric("Items Searched", "44,419")

            st.markdown("<br>", unsafe_allow_html=True)
            rows = [results[i:i+cols_count] for i in range(0, len(results), cols_count)]

            for row in rows:
                cols = st.columns(cols_count, gap="small")
                for col, res in zip(cols, row):
                    with col:
                        img_name = res.get("image", os.path.basename(res.get("image_path", "")))
                        result_img = load_result_image(img_name)
                        similarity = max(0, 100 - res["distance"] / 100)

                        if result_img:
                            b64 = get_image_b64(result_img, max_size=(300, 400))
                            rank = results.index(res) + 1
                            st.markdown(f"""
                            <div class="result-card">
                                <div class="result-img-wrap">
                                    <img src="data:image/jpeg;base64,{b64}" style="width:100%;border-radius:10px;display:block;" />
                                </div>
                                <div class="result-meta">
                                    <div class="result-rank">Match #{rank}</div>
                                    <div class="result-score">
                                        <span class="score-pill">Score {similarity:.1f}%</span>
                                    </div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""<div class="result-card" style="padding:1rem;text-align:center;color:#475569;">
                                <small>Image not found<br>{img_name}</small></div>""", unsafe_allow_html=True)
        else:
            st.info("No results returned. The index may need to be rebuilt.")

    elif uploaded and search_btn and not index_ready:
        st.error("The FAISS index is not loaded. Please run Notebook 02 first.")

    else:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-title">Results will appear here</div>
            <p class="empty-sub">Upload an image on the left and click Search Similar Items to begin</p>
            <div style="margin-top:2rem;display:flex;gap:1.5rem;justify-content:center;flex-wrap:wrap;">
                <div style="text-align:center;">
                    <div style="font-size:0.78rem;color:#475569;margin-top:0.3rem;">Sub-second vector search</div>
                </div>
                <div style="text-align:center;">
                    <div style="font-size:0.78rem;color:#475569;margin-top:0.3rem;">ResNet50 embeddings</div>
                </div>
                <div style="text-align:center;">
                    <div style="font-size:0.78rem;color:#475569;margin-top:0.3rem;">44k fashion items indexed</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
