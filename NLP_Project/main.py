import pandas as pd
import numpy as np
import re
import nltk
import warnings
warnings.filterwarnings("ignore")

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
df = pd.read_csv("sample_data.csv")

# Preprocessing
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

df['cleaned_text'] = df['text'].apply(preprocess_text)

# TF-IDF
tfidf = TfidfVectorizer(
    max_features=200,
    ngram_range=(1,2),
    max_df=0.9,
    min_df=1,
    lowercase=True,
    stop_words='english'
)

X = tfidf.fit_transform(df['cleaned_text'])
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Model
model = LogisticRegression(
    C=0.1,
    max_iter=3000,
    class_weight='balanced',
    multi_class='multinomial',
    solver='lbfgs',
    random_state=42
)

model.fit(X_train, y_train)

# Cross-validation score
cv_scores = cross_val_score(model, X_train, y_train, cv=5)

# Evaluation
y_pred = model.predict(X_test)

print("\n" + "="*50)
print("HATE SPEECH DETECTION - MODEL EVALUATION")
print("="*50)
print(f"\nCross-Validation Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"\nTest Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Positive (0)', 'Hate Speech (1)']))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("="*50)

# Save model
with open("hate_speech_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("Model saved successfully!")
