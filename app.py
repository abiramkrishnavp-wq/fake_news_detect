import streamlit as st
import joblib
import re
import time
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Veritas AI | Fake News Detector",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    try:
        model = joblib.load('fake_news_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        return None, None

model, vectorizer = load_models()

# --- PREPROCESSING ---
def preprocess_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    stop_words = set(stopwords.words('english'))
    words = text.split()
    stemmer = PorterStemmer()
    filtered_words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(filtered_words)

# --- SESSION STATE (Fixes the Button Issue) ---
if 'input_text' not in st.session_state:
    st.session_state.input_text = ""

def set_real_example():
    st.session_state.input_text = "WASHINGTON (Reuters) - The head of the U.S. Environmental Protection Agency said on Monday that he does not agree that carbon dioxide is a primary contributor to global warming. The EPA Administrator stated this in an interview with CNBC."

def set_fake_example():
    st.session_state.input_text = "BREAKING: Government secretly hiding alien technology in Area 51! Doctors are baffled by this new discovery that cures all diseases instantly. Share this before it gets deleted by the media!"

# --- SIDEBAR ---
with st.sidebar:
    st.title("Veritas AI")
    st.markdown("### 🛡️ Truth Detection System")
    st.info("Classifies news as Real or Fake based on linguistic patterns.")
    st.markdown("---")
    st.markdown("### 🧪 Test Controls")
    # These buttons now use callbacks to set the text immediately
    st.button("🟢 Load REAL News Example", on_click=set_real_example, use_container_width=True)
    st.button("🔴 Load FAKE News Example", on_click=set_fake_example, use_container_width=True)

# --- MAIN LAYOUT ---
st.markdown("# 📰 Fake News Detection System")

col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("📝 Input News Content")
    # The text_area is now connected to session_state
    user_input = st.text_area(
        "Paste article text or headline here:", 
        height=250, 
        placeholder="Type here...",
        key="input_text"  # This connects the box to the buttons
    )
    
    analyze_button = st.button("🔍 Analyze Veracity", type="primary", use_container_width=True)

    # --- ANALYSIS LOGIC ---
    if analyze_button:
        if not model:
            st.error("⚠️ Model files missing! Run `train_model.py` first.")
        elif not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing linguistic patterns..."):
                time.sleep(1) # Visual effect
                
                # Processing
                clean_input = preprocess_text(user_input)
                input_vector = vectorizer.transform([clean_input])
                probs = model.predict_proba(input_vector)[0]
                
                # Logic: Class 0 = Fake, Class 1 = Real
                fake_prob = probs[0]
                real_prob = probs[1]
                
                # Display Results in Col2
                with col2:
                    st.subheader("📊 Analysis Results")
                    
                    if real_prob >= 0.50:
                        confidence = real_prob
                        st.markdown(f"""
                        <div style="background-color:#d4edda; padding:20px; border-radius:10px; border-left:5px solid #28a745;">
                            <h2 style="color:#155724; margin:0;">✅ LIKELY REAL</h2>
                            <p style="color:#155724;">Matches reliable news patterns.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.balloons()
                    else:
                        confidence = fake_prob
                        st.markdown(f"""
                        <div style="background-color:#f8d7da; padding:20px; border-radius:10px; border-left:5px solid #dc3545;">
                            <h2 style="color:#721c24; margin:0;">🚨 LIKELY FAKE</h2>
                            <p style="color:#721c24;">Matches misinformation patterns.</p>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("### Confidence Score")
                    st.progress(float(confidence))
                    st.caption(f"The AI is **{confidence:.1%}** confident.")
                    
                    # --- DEBUG EXPANDER (To help you understand why) ---
                    with st.expander("🛠️ View Raw Data (Debug)"):
                        st.write(f"Real Probability: {real_prob:.4f}")
                        st.write(f"Fake Probability: {fake_prob:.4f}")
                        st.write("Processed Text:", clean_input)