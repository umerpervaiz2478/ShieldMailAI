import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page configuration
st.set_page_config(
    page_title="ShieldMail AI - Spam Detector",
    page_icon="🛡️",
    layout="centered"
)

# Load Model & Tokenizer
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model('spam_detection_lstm_model.keras')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

try:
    model, tokenizer = load_assets()
    assets_loaded = True
except Exception as e:
    st.error(f"Error loading model or tokenizer: {e}")
    assets_loaded = False

# Header
st.title("🛡️ ShieldMail AI")
st.subheader("Email Spam Detection using Bidirectional LSTM")
st.write("Enter the contents of an email below to analyze whether it is spam or legitimate.")

# Input field
email_text = st.text_area("Email Content", height=200, placeholder="Paste the email body or message here...")

# Custom CSS to style prediction outputs
st.markdown("""
<style>
.spam-box {
    background-color: #ffebe9;
    border-left: 5px solid #ff4d4f;
    padding: 15px;
    border-radius: 5px;
    color: #a61d24;
}
.ham-box {
    background-color: #e6f7ff;
    border-left: 5px solid #1890ff;
    padding: 15px;
    border-radius: 5px;
    color: #0050b3;
}
</style>
""", unsafe_allowed_html=True)

if st.button("Analyze Email", type="primary"):
    if not assets_loaded:
        st.error("Model assets could not be loaded. Please check your directories.")
    elif not email_text.strip():
        st.warning("Please enter some email content first!")
    else:
        with st.spinner("Analyzing patterns and processing tokens..."):
            # Preprocess
            clean_text = email_text.lower()
            
            # Tokenize & pad
            sequences = tokenizer.texts_to_sequences([clean_text])
            padded = pad_sequences(sequences, maxlen=500, padding='post')
            
            # Predict
            prediction = float(model.predict(padded)[0][0])
            is_spam = prediction > 0.5
            confidence = prediction if is_spam else (1 - prediction)
            
            # Results display
            st.write("--- ")
            if is_spam:
                st.markdown(f"""
                <div class='spam-box'>
                    <h3>⚠️ Spam Detected</h3>
                    <p>Our model has classified this email as <strong>SPAM</strong> with <strong>{confidence * 100:.2f}%</strong> confidence.</p>
                </div>
                """, unsafe_allowed_html=True)
            else:
                st.markdown(f"""
                <div class='ham-box'>
                    <h3>✅ Legitimate Email</h3>
                    <p>Our model has classified this email as <strong>SAFE / HAM</strong> with <strong>{confidence * 100:.2f}%</strong> confidence.</p>
                </div>
                """, unsafe_allowed_html=True)
