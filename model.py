import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# Sample dataset (we will replace later)
data = {
    "text": [
        "Click here to verify your bank account urgently",
        "Your Amazon order has been shipped",
        "Update your password immediately",
        "Meeting scheduled tomorrow at 10 AM",
        "Congratulations! You won a lottery"
    ],
    "label": [1, 0, 1, 0, 1]  # 1 = phishing, 0 = safe
}

df = pd.DataFrame(data)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained and saved!")