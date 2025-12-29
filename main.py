import pandas as pd
import numpy as np
import re
import nltk
import pickle
import os

from nltk.corpus import stopwords
import gensim.downloader as api

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping

# --------------------------------------------------
# One-time NLTK setup
# --------------------------------------------------
nltk.download("stopwords")
STOP_WORDS = set(stopwords.words("english"))

# --------------------------------------------------
# Config (Must match Streamlit app)
# --------------------------------------------------
MAX_WORDS = 5000
MAX_LEN = 120
EMBEDDING_DIM = 100

# --------------------------------------------------
# Load dataset (Update path if needed)
# --------------------------------------------------


df = pd.read_csv(r'C:\Users\Hp\Desktop\AI\NLP PROJECT\finalDataset0.2.csv')

# Ensure columns exist
if "teaching" not in df.columns or "sentiment" not in df.columns:
    raise ValueError("Dataset must have 'teaching' and 'sentiment' columns!")

texts = df["teaching"].astype(str).values
labels = df["sentiment"].values

# Convert labels from (-1, 0, 1) → (0, 1, 2)
labels = labels + 1

# --------------------------------------------------
# Text preprocessing
# --------------------------------------------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = [word for word in text.split() if word not in STOP_WORDS]
    return " ".join(tokens)

texts = [preprocess_text(t) for t in texts]

# --------------------------------------------------
# Tokenization & Padding
# --------------------------------------------------
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)
padded_sequences = pad_sequences(
    sequences, maxlen=MAX_LEN, padding="post", truncating="post"
)

# Save tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# --------------------------------------------------
# Load GloVe Embeddings
# --------------------------------------------------
print("🔄 Loading GloVe embeddings (100d)...")
glove_vectors = api.load("glove-wiki-gigaword-100")
print("✅ GloVe loaded successfully!")

word_index = tokenizer.word_index

# --------------------------------------------------
# Create Embedding Matrix
# --------------------------------------------------
embedding_matrix = np.zeros((MAX_WORDS, EMBEDDING_DIM))

for word, index in word_index.items():
    if index < MAX_WORDS and word in glove_vectors:
        embedding_matrix[index] = glove_vectors[word]

# --------------------------------------------------
# Build BiLSTM Model
# --------------------------------------------------
model = Sequential([
    Embedding(
        input_dim=MAX_WORDS,
        output_dim=EMBEDDING_DIM,
        weights=[embedding_matrix],
        input_length=MAX_LEN,
        trainable=True
    ),

    Bidirectional(LSTM(128, return_sequences=True)),
    Dropout(0.3),

    Bidirectional(LSTM(64)),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dropout(0.2),

    Dense(3, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --------------------------------------------------
# Train Model
# --------------------------------------------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

model.fit(
    padded_sequences,
    labels,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop]
)

# --------------------------------------------------
# Save Model
# --------------------------------------------------
model.save("sentiment_lstm_model.keras")

print("✅ BiLSTM model with GloVe saved successfully!")
print("✅ Tokenizer saved as 'tokenizer.pkl'!")


