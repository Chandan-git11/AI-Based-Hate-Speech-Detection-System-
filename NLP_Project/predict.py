import pandas as pd
import numpy as np
import re
import nltk
import pickle
import warnings
warnings.filterwarnings("ignore")

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# Load saved model and vectorizer
with open("hate_speech_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

# Preprocessing setup
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [lemmatizer.lemmatize(word)
             for word in words
             if word not in stop_words and len(word) > 2]
    return ' '.join(words)

def predict_hate_speech(user_input):
    """Predict if text is hate speech"""
    # Preprocess
    cleaned_text = preprocess_text(user_input)
    
    # Vectorize
    X = tfidf.transform([cleaned_text])
    
    # Predict
    prediction = model.predict(X)[0]
    confidence = model.predict_proba(X)[0]
    
    return prediction, confidence

# Main program
print("\n" + "="*60)
print("HATE SPEECH DETECTION SYSTEM")
print("="*60)
print("\nType 'exit' to quit the program")
print("-"*60 + "\n")

while True:
    user_input = input("Enter text to evaluate: ").strip()
    
    if user_input.lower() == 'exit':
        print("\nThank you for using the Hate Speech Detection System!")
        break
    
    if not user_input:
        print("Please enter some text!\n")
        continue
    
    prediction, confidence = predict_hate_speech(user_input)
    
    # Display results
    print("\n" + "-"*60)
    print(f"Input Text: {user_input}")
    print("-"*60)
    
    if prediction == 0:
        result = "✓ POSITIVE/NEUTRAL (Not Hate Speech)"
        color = "GREEN"
    else:
        result = "✗ HATE SPEECH DETECTED"
        color = "RED"
    
    print(f"Prediction: {result}")
    print(f"\nConfidence Scores:")
    print(f"  - Positive/Neutral: {confidence[0]:.2%}")
    print(f"  - Hate Speech:      {confidence[1]:.2%}")
    print("-"*60 + "\n")
