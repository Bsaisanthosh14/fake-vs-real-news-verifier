# NewsVerify AI - Project Architecture

## 1. Frontend
- HTML provides the webpage structure.
- CSS provides the dark theme and responsive design.
- JavaScript handles user input and API requests.

## 2. Backend
- Flask manages HTTP requests.
- The `/api/predict` endpoint receives news text.
- Input validation checks the submitted text.

## 3. Machine Learning
- TF-IDF converts news text into numerical features.
- Logistic Regression classifies the news.
- The trained model is loaded from news_pipeline.pkl.

## 4. Prediction Output
The application displays:
- Predicted category: FAKE or TRUE
- Prediction confidence
- Fake probability
- True probability
- Important N-grams

## 5. Application Workflow

User Input
    ↓
HTML and JavaScript
    ↓
Flask API
    ↓
Prediction Module
    ↓
TF-IDF and Logistic Regression
    ↓
Prediction Results
    ↓
Website Display

## 6. Limitation
The system provides an ML-based classification, not independent verification of news facts.
