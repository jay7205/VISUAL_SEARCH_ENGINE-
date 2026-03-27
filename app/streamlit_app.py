import streamlit as st
import requests
from PIL import Image
import os
import base64
from io import BytesIO

# --- PAGE CONFIG ---
st.set_page_config(page_title="Visionary Search | Visual AI", layout="wide", initial_sidebar_state="collapsed")

# --- CUSTOM CSS ---
def local_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    .stApp {
        background: transparent;
    }
    
    /* Header Styling */
    .header-container {
        text-align: center;
        padding: 3rem 1rem;
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .header-title {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(to right, #60a5fa, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        font-size: 1.2rem;
        color: #94a3b8;
        font-weight: 300;
    }
    
    /* Card Styling */
    .product-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 15px;
        padding: 1rem;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border: 1px solid rgba(255, 255, 255, 0.05);
        height: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: space-between;
    }
    
    .product-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
        border-color: rgba(96, 165, 250, 0.5);
    }
    
    .product-image {
        border-radius: 10px;
        width: 100%;
        object-fit: cover;
        margin-bottom: 1rem;
    }
    
    .score-badge {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.5rem;
    }
    
    /* Search Button Styling */
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.75rem;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        opacity: 0.9;
        transform: scale(1.02);
        color: white;
    }
    
    /* Upload Section */
    .upload-box {
        border: 2px dashed rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        background: rgba(255, 255, 255, 0.02);
    }
    </style>
    """, unsafe_allow_html=True)

local_css()

# --- HELPER FUNCTIONS ---
def get_image_base64(img_path):
    with open(img_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

def render_card(img_path, score):
    if os.path.exists(img_path):
        encoded = get_image_base64(img_path)
        img_html = f"data:image/jpeg;base64,{encoded}"
        filename = os.path.basename(img_path)
        
        # Mock web search link
        search_query = filename.replace('.jpg','').replace('.jpeg','').replace('_',' ')
        google_search_url = f"https://www.google.com/search?q={search_query}&tbm=isch"
        
        st.markdown(f"""
        <div class="product-card">
            <img src="{img_html}" class="product-image">
            <div style="font-weight: 600; font-size: 0.9rem; margin-bottom: 0.5rem; color: #e2e8f0;">{filename}</div>
            <div class="score-badge">Similarity: {max(0, 100 - (score*10)):.1f}%</div>
            <a href="{google_search_url}" target="_blank" style="text-decoration: none; margin-top: 1rem; width: 100%;">
                <div style="text-align: center; background: rgba(255, 255, 255, 0.1); color: #60a5fa; padding: 0.5rem; border-radius: 8px; font-size: 0.8rem; border: 1px solid rgba(96, 165, 250, 0.3);">
                    Search on Web 🌐
                </div>
            </a>
        </div>
        """, unsafe_allow_html=True)

# --- MAIN UI ---
st.markdown('<div class="header-container">', unsafe_allow_html=True)
st.markdown('<div class="header-title">Visionary Search</div>', unsafe_allow_html=True)
st.markdown('<div class="header-subtitle">Advanced Deep Learning Visual Retrieval Engine</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# Layout
left_col, right_col = st.columns([1, 2.5], gap="large")

with left_col:
    st.markdown('<div class="upload-box">', unsafe_allow_html=True)
    st.subheader("📤 Upload Object")
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption='Query Image', use_column_width=True)
        search_clicked = st.button('✨ Find Matches')
    st.markdown('</div>', unsafe_allow_html=True)

with right_col:
    if uploaded_file and search_clicked:
        with st.spinner('Neural engine processing...'):
            try:
                # Send file to API
                files = {"file": uploaded_file.getvalue()}
                response = requests.post("http://localhost:8000/search", files=files)
                
                if response.status_code == 200:
                    results = response.json().get("results", [])
                    
                    st.subheader(f"🔍 Recommended for you")
                    
                    if not results:
                        st.warning("No matches found in the current vector space.")
                    else:
                        # Grid Display
                        grid_rows = (len(results) + 2) // 3
                        for r in range(grid_rows):
                            cols = st.columns(3)
                            for c in range(3):
                                idx = r * 3 + c
                                if idx < len(results):
                                    with cols[c]:
                                        render_card(results[idx]["image_path"], results[idx]["distance"])
                else:
                    st.error("Neural Backend Connection Error. Please verify the API is active.")
            except Exception as e:
                st.error(f"Error connecting to backend: {e}")
                st.info("Ensure the FastAPI server is running on port 8000.")
    elif uploaded_file:
        st.info("Click 'Find Matches' to start the neural search.")
    else:
        # Hero Section / Placeholder
        st.markdown("""
        <div style="background: rgba(255, 255, 255, 0.02); border-radius: 20px; padding: 4rem; text-align: center; border: 1px solid rgba(255, 255, 255, 0.05);">
            <div style="font-size: 4rem; margin-bottom: 2rem;">🖼️</div>
            <h2 style="color: #94a3b8;">Awaiting Query...</h2>
            <p style="color: #64748b;">Upload an image on the left to explore visually similar items across our neural index.</p>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; font-size: 0.8rem;'>"
    "Powered by ResNet50 Architecture & FAISS Vector Search | Deep Learning Project"
    "</div>", 
    unsafe_allow_html=True
)
