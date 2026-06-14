import pandas as pd
import numpy as np
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Prepare Synthetic Dataset
# In a real project, you would load a large CSV from Kaggle/HuggingFace
data = {
    "text": [
        "Women are better at housework than men.", "Men are natural leaders.",
        "That person is a thug because of their neighborhood.", "He is a radical extremist.",
        "Illegal aliens should be deported.", "She is too emotional for this job.",
        "The meeting was very productive.", "I love learning about new cultures.",
        "Weather is great today.", "Science is the study of the natural world.",
        "All religions should be respected.", "The project was completed on time.",
        "He is a hard worker.", "The data shows a clear trend.",
        "Terrorists often come from that specific region.", "He is just another minority hire.",
        "People from that country are naturally lazy.", "She's a typical housewife."
    ],
    "is_biased": [
        1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1
    ]
}

df = pd.DataFrame(data)

def train_model():
    print("Starting ML Model Training...")
    
    # 2. Preprocessing
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    X = vectorizer.fit_transform(df['text'])
    y = df['is_biased']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Training
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # 4. Evaluation
    y_pred = model.predict(X_test)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # 5. Save Model and Vectorizer
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    joblib.dump(model, os.path.join(model_dir, "bias_model.joblib"))
    joblib.dump(vectorizer, os.path.join(model_dir, "vectorizer.joblib"))
    
    print(f"Model and Vectorizer saved to {model_dir}")

if __name__ == "__main__":
    train_model()
