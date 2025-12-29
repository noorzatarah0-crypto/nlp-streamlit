import streamlit as st
import pickle
import re
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# MUST be first Streamlit command

st.set_page_config(
    page_title="Student Feedback Sentiment Analysis",
    layout="centered"
)


# CONFIG stremlit

MAX_LEN = 120
MODEL_FILE = "sentiment_lstm_model.keras"
TOKENIZER_FILE = "tokenizer.pkl"


# downloading the model

@st.cache_resource
def load_sentiment_model():
    if not os.path.exists(MODEL_FILE):
        st.error(f"❌ Model file not found: {MODEL_FILE}")
        st.stop()
    return load_model(MODEL_FILE)


# WE ARE LOADING TOKENIZER

@st.cache_resource
def load_tokenizer():
    if not os.path.exists(TOKENIZER_FILE):
        st.error(f"❌ Tokenizer file not found: {TOKENIZER_FILE}")
        st.stop()
    with open(TOKENIZER_FILE, "rb") as f:
        return pickle.load(f)

model = load_sentiment_model()
tokenizer = load_tokenizer()


# TEXT PREPROCESSING

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

# RULE-BASED SENTIMENT (temporary fix)

def rule_based_sentiment(text):
    lower = text.lower()
    negative_words = ["bad", "worst", "terrible", "awful", "poor", "hate"]
    neutral_words = ["okay", "fine", "average", "not bad", "so-so"]
    positive_words = ["good", "great", "excellent", "love", "amazing", "fantastic"]

    if any(word in lower for word in negative_words):
        return np.array([1.0, 0.0, 0.0]), 0
    if any(word in lower for word in neutral_words):
        return np.array([0.0, 1.0, 0.0]), 1
    if any(word in lower for word in positive_words):
        return np.array([0.0, 0.0, 1.0]), 2
    return None  # use model if no rule matches


# PREDICTION FUNCTION

def predict_sentiment(text):
    # Try rule-based first
    rule_result = rule_based_sentiment(text)
    if rule_result is not None:
        return rule_result

    # Otherwise use model
    processed = preprocess_text(text)
    sequence = tokenizer.texts_to_sequences([processed])
    padded = pad_sequences(sequence, maxlen=MAX_LEN, padding="post")
    prediction = model.predict(padded, verbose=0)[0]
    predicted_index = int(np.argmax(prediction))
    return prediction, predicted_index


# LABEL MAP
SENTIMENT_MAP = {
    0: "Negative 😞",
    1: "Neutral 😐",
    2: "Positive 😊"
}

# STREAMLIT 

st.title("📊 Student Feedback Sentiment Analysis")
st.write("Enter student feedback and click **Predict Sentiment**.")

user_input = st.text_area("Feedback", height=150)

if st.button("Predict Sentiment"):
    if not user_input.strip():
        st.warning("Please enter some feedback text.")
    else:
        probs, index = predict_sentiment(user_input)
        st.success(f"**Predicted Sentiment:** {SENTIMENT_MAP[index]}")

        st.write("**Confidence Scores:**")
        st.write(f"Negative : {probs[0]:.2f}")
        st.write(f"Neutral : {probs[1]:.2f}")
        st.write(f"Positive : {probs[2]:.2f}")



