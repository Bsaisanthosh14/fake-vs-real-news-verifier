Fake vs True News Verifier

An AI-powered web application that analyzes news text and predicts whether it is likely to be FAKE or TRUE using Machine Learning.

Project Overview

Fake vs True News Verifier uses Natural Language Processing (NLP) and Machine Learning to classify news content.

The application provides:

- News classification (FAKE / TRUE)
- Prediction confidence
- Fake and true probability scores
- Important words and phrases (N-grams) influencing the prediction
- A modern, responsive web interface

Technologies Used

- Python – Core programming language
- Flask – Backend web framework
- Scikit-learn – Machine Learning
- TF-IDF – Text feature extraction
- Logistic Regression – Classification algorithm
- HTML, CSS, JavaScript – Frontend

Project Structure

fake-vs-real-news-verifier/
│
├── app.py
├── prediction.py
├── prediction_api.py
├── train_model.py
├── clean_data.py
├── split_data.py
├── tfidf_features.py
├── inspect_data.py
├── news_pipeline.pkl
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
│
└── tests/
    └── test_app.py

Installation and Setup

1. Clone the repository:

git clone https://github.com/Bsaisanthosh14/fake-vs-real-news-verifier.git

2. Open the project directory:

cd fake-vs-real-news-verifier

3. Install dependencies:

pip install -r requirements.txt

4. Start the application:

python3 app.py

5. Open your browser:

http://127.0.0.1:5000

How It Works

1. User enters news text.
2. Frontend sends the text to the Flask API.
3. TF-IDF converts text into numerical features.
4. Logistic Regression predicts the news category.
5. The application displays the prediction and probability scores.

Important Note

This application provides a machine-learning prediction, not independent verification of factual accuracy. Always consult reliable sources before trusting a news claim.

Project Status

Development in progress.

Contributors

Developed as a collaborative AI/ML academic project.
