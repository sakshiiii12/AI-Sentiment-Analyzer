# ============================
# app.py
# ============================

import streamlit as st
import joblib
import nltk
import re
from utils import clean_text
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ============================
# Download NLTK Stopwords
# ============================

nltk.download("stopwords")

# ============================
# Load Saved Model & Vectorizer
# ============================

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "model", "model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "model", "vectorizer.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# ============================
# Text Cleaning Function
# ============================

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):

    review = re.sub('[^a-zA-Z]', ' ', text)
    review = review.lower()
    review = review.split()

    review = [
        stemmer.stem(word)
        for word in review
        if word not in stop_words
    ]

    review = " ".join(review)

    return review

# ============================
# Streamlit Page Config
# ============================

st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
)

# ============================
# Custom CSS Styling
# ============================

st.markdown("""
<style>

body {
    background-color: #0f172a;
}

.main {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}

.title {
    text-align: center;
    font-size: 55px;
    font-weight: bold;
    color: #38bdf8;
    margin-top: 10px;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #cbd5e1;
    margin-bottom: 30px;
}

.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 15px;
    border: 2px solid #38bdf8;
    padding: 15px;
    font-size: 18px;
}

.stButton > button {
    width: 100%;
    height: 55px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(to right, #06b6d4, #3b82f6);
    color: white;
    font-size: 20px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: scale(1.02);
}

.result-positive {
    background-color: #14532d;
    color: #bbf7d0;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 30px;
    font-weight: bold;
    margin-top: 25px;
}

.result-negative {
    background-color: #7f1d1d;
    color: #fecaca;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 30px;
    font-weight: bold;
    margin-top: 25px;
}

.footer {
    text-align: center;
    margin-top: 40px;
    color: gray;
    font-size: 15px;
}

</style>
""", unsafe_allow_html=True)

# ============================
# Header Section
# ============================

st.markdown(
    '<div class="title">💬 AI Sentiment Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Analyze Comments Using Machine Learning</div>',
    unsafe_allow_html=True
)

# ============================
# User Input
# ============================

user_input = st.text_area(
    "✍️ Enter Your Comment",
    height=180,
    placeholder="Example: I really love this product..."
)

# ============================
# Prediction Button
# ============================

if st.button("🔍 Analyze Sentiment"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter a comment first!")

    else:

        # Clean Text
        cleaned_text = clean_text(user_input)

        # Convert Text to Vector
        vector_input = vectorizer.transform([cleaned_text])

        # Prediction
        prediction = model.predict(vector_input)[0]

        # Probability Score
        probability = model.predict_proba(vector_input)

        positive_score = round(probability[0][1] * 100, 2)
        negative_score = round(probability[0][0] * 100, 2)

        # Display Result

        if prediction == 1:

            st.markdown(
                f"""
                <div class="result-positive">
                    😊 POSITIVE COMMENT <br><br>
                    Confidence Score: {positive_score}%
                </div>
                """,
                unsafe_allow_html=True
            )

            st.balloons()

        else:

            st.markdown(
                f"""
                <div class="result-negative">
                    😠 NEGATIVE COMMENT <br><br>
                    Confidence Score: {negative_score}%
                </div>
                """,
                unsafe_allow_html=True
            )

# ============================
# Footer
# ============================

st.markdown(
    '<div class="footer">Made with ❤️ using Streamlit & Machine Learning</div>',
    unsafe_allow_html=True
)