import pandas as pd
import pickle
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv("../data/spam.csv", encoding="latin-1")
df = df[["label", "message"]]

df["label"] = df["label"].map({"ham": 0, "spam": 1})

# -------------------------
# Text Cleaning (IMPORTANT)
# -------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z]', ' ', text)
    return text

df["message"] = df["message"].apply(clean_text)

# -------------------------
# Vectorization
# -------------------------
vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
X = vectorizer.fit_transform(df["message"])
y = df["label"]

# -------------------------
# Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Model Training
# -------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------
# Evaluation
# -------------------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# -------------------------
# Save Model & Vectorizer
# -------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ model.pkl & vectorizer.pkl saved successfully")
