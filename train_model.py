import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score

nltk.download('stopwords')

# Load data
fake = pd.read_csv('dataset/Fake.csv')
true = pd.read_csv('dataset/True.csv')

# Labels
fake['label'] = 0
true['label'] = 1

# Merge
df = pd.concat([fake, true])

# Shuffle
df = df.sample(frac=1)

# Combine text
df['content'] = df['title'] + " " + df['text']

# Stopwords
stop_words = set(stopwords.words('english'))

# Cleaning
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Apply cleaning
df['cleaned'] = df['content'].apply(clean_text)

# Features
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df['cleaned'])

y = df['label']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train
model = PassiveAggressiveClassifier(max_iter=50)

model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)

# Accuracy
score = accuracy_score(y_test, pred)

print("Accuracy:", score)

# Save
joblib.dump(model, 'model/model.pkl')

joblib.dump(vectorizer, 'model/vectorizer.pkl')

print("Model saved successfully!")