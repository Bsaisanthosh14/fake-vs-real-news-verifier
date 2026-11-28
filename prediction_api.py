from pathlib import Path

import joblib
import numpy as np

# Load the model relative to this file so the app works from any working directory.
MODEL_PATH = Path(__file__).resolve().parent / "news_pipeline.pkl"
model = joblib.load(MODEL_PATH)


def predict_news(news):

    prediction = model.predict([news])[0]
    probabilities = model.predict_proba([news])[0]

    fake_probability = probabilities[0] * 100
    true_probability = probabilities[1] * 100

    confidence = max(fake_probability, true_probability)

    result = "FAKE" if prediction == 0 else "TRUE"

    # Extract important n-grams
    tfidf = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    features = tfidf.transform([news])
    feature_names = tfidf.get_feature_names_out()
    coefficients = classifier.coef_[0]

    contributions = features.toarray()[0] * coefficients

    if prediction == 1:
        indices = np.argsort(contributions)[::-1]
    else:
        indices = np.argsort(contributions)

    important_ngrams = []

    for index in indices:

        if features[0, index] > 0:

            contribution = contributions[index]

            if (prediction == 1 and contribution > 0) or \
               (prediction == 0 and contribution < 0):

                important_ngrams.append(feature_names[index])

                if len(important_ngrams) == 10:
                    break

    return {
        "prediction": result,
        "fake_probability": round(float(fake_probability), 2),
        "true_probability": round(float(true_probability), 2),
        "confidence": round(float(confidence), 2),
        "important_ngrams": important_ngrams
    }
