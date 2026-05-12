# 📰 AI Fake News Detection System

An intelligent Machine Learning and NLP-based web application that detects whether a news article is **Fake** or **Real** using advanced text analysis techniques.

---

## 📌 Project Overview

The **AI Fake News Detection System** is designed to identify misleading or false news content using Natural Language Processing (NLP) and Machine Learning algorithms.

With the rapid growth of social media and online platforms, fake news spreads rapidly and can influence public opinion, create confusion, and spread misinformation. This project helps users verify the authenticity of news articles by analyzing textual patterns and predicting whether the news is genuine or fake.

The system accepts news content as input, preprocesses the text using NLP techniques, converts it into numerical vectors using **TF-IDF Vectorization**, and classifies it using the **PassiveAggressiveClassifier** model.

---

## 🚀 Features

- ✅ Fake news classification
- ✅ NLP-based text preprocessing
- ✅ TF-IDF vectorization
- ✅ PassiveAggressiveClassifier model
- ✅ Flask-based web application
- ✅ Fast and accurate predictions
- ✅ User-friendly interface

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Flask | Backend web framework |
| Scikit-learn | Machine Learning library |
| NLP | Text preprocessing and analysis |
| TF-IDF Vectorizer | Feature extraction |
| HTML/CSS | Frontend design |

---

## ⚙️ Working Process

### 1️⃣ Data Collection
A dataset containing fake and real news articles is collected for training and testing the model.

### 2️⃣ Data Preprocessing
The news text is cleaned and processed using NLP techniques such as:
- Lowercasing
- Removing punctuation
- Removing stopwords
- Tokenization
- Text normalization

### 3️⃣ Feature Extraction
The processed text is converted into numerical vectors using **TF-IDF Vectorization**, which helps the model understand important keywords and patterns.

### 4️⃣ Model Training
The **PassiveAggressiveClassifier** algorithm is trained on the processed dataset to classify news articles.

### 5️⃣ Prediction
Users enter a news article in the web application, and the model predicts whether the news is:
- **Fake News**
- **Real News**

---

## 🧠 Machine Learning Algorithm

### PassiveAggressiveClassifier

The project uses the **PassiveAggressiveClassifier**, which is highly efficient for large-scale text classification tasks.

### Why PassiveAggressiveClassifier?
- Fast training speed
- High accuracy
- Efficient for NLP tasks
- Suitable for real-time predictions
- Handles large text datasets effectively

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Accuracy | 96% |
| Model | PassiveAggressiveClassifier |
| NLP Technique | TF-IDF Vectorization |
| Application Type | Web-Based |

---

## 🌐 Web Application

The Flask-based web application provides a simple and interactive interface where users can:

- Paste or type news content
- Click the prediction button
- Instantly check whether the news is Fake or Real

The interface is lightweight, responsive, and easy to use.

---

## 📂 Project Structure

```bash
AI-Fake-News-Detection/
│
├── static/
│   └── style.css
│
├── templates/
│   └── index.html
│
├── app.py
├── model.pkl
├── vectorizer.pkl
├── news.csv
├── requirements.txt
└── README.md
