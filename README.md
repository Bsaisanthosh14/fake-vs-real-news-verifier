# Fake vs True News Verifier

An AI-powered news text classifier built with Python, Flask, scikit-learn, TF-IDF, and logistic regression. It predicts whether text resembles examples labeled FAKE or TRUE and shows class probabilities and influential n-grams. This is a machine-learning estimate, not independent fact-checking.

## Try the GitHub Pages app

Open the [NewsVerify AI website](https://bsaisanthosh14.github.io/fake-vs-real-news-verifier/). The static page runs the trained model in your browser; the article text is not sent to a server. The model is an exported version of the project's TF-IDF and logistic-regression pipeline.

## Run the Flask app locally

Requirements: Python 3.9 or newer and the packages in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

Open the local address printed by Flask. The home page is `/`; predictions are available at `POST /api/predict` with JSON such as:

```json
{"news": "Article text to analyze"}
```

The API validates inputs and returns a prediction, confidence, fake/true probabilities, and important n-grams. The input limit is 20,000 characters.

## Prepare data and retrain

To retrain, place the Kaggle-style `Fake.csv` and `True.csv` files in `dataset/`. Both need `title` and `text` columns.

```bash
python clean_data.py
python inspect_data.py
python split_data.py
python train_model.py
```

This creates `dataset/cleaned_news.csv` and trains `news_pipeline.pkl`. The cleaned dataset is excluded from Git; the currently trained model and its browser export are included. To use CSV files from elsewhere, pass `--fake`, `--true`, and optionally `--output` to `clean_data.py`.

## Run checks

```bash
python -m unittest discover -s tests -v
```

## Project structure

- `app.py`, `templates/`, `static/`: local Flask app and interface
- `prediction_api.py`, `prediction.py`: web and command-line predictions
- `clean_data.py`, `inspect_data.py`, `split_data.py`: dataset preparation and inspection
- `tfidf_features.py`, `train_model.py`: feature exploration and model training
- `docs/`: GitHub Pages interface and browser model
- `PROJECT_ARCHITECTURE.md`: system workflow
