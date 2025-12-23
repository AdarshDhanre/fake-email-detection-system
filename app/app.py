import os
import pickle
import re
import streamlit as st

# -------------------------
# Absolute path to project root
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # points to app folder
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

# -------------------------
# Load Model & Vectorizer
# -------------------------
MODEL_PATH = os.path.join(PROJECT_ROOT, "ml_model", "model.pkl")
VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "ml_model", "vectorizer.pkl")

model = pickle.load(open(MODEL_PATH, "rb"))
vectorizer = pickle.load(open(VECTORIZER_PATH, "rb"))

# -------------------------
# Text cleaning
# -------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z]', ' ', text)
    return text

# -------------------------
# Streamlit UI
# -------------------------
st.title("📧 Spam Message Detection")

msg = st.text_area("Enter your message")


if st.button("Predict"):
    cleaned_msg = clean_text(msg)
    vectorized_msg = vectorizer.transform([cleaned_msg])
    

    prediction = model.predict(vectorized_msg)[0]

    

    if prediction == 1:
        st.error("🚨 Spam Message")
    else:
        st.success("✅ Not Spam")
# Streamlit me display

 
    pred = model.predict(vectorized_msg)[0]
    st.write("Raw Prediction:")
    st.write(pred)