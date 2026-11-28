from pathlib import Path

import joblib
import numpy as np

# Load saved ML pipeline
model = joblib.load(Path(__file__).resolve().parent / "news_pipeline.pkl")


def predict_news(news):

    if not news.strip():
        print("Please enter some news text.")
        return

    # Predict class
    prediction = model.predict([news])[0]

    # Get class probabilities
    probabilities = model.predict_proba([news])[0]

    fake_probability = probabilities[0] * 100
    true_probability = probabilities[1] * 100

    # Get prediction confidence
    confidence = max(fake_probability, true_probability)

    # Display result
    print("\n===== NEWS VERIFICATION RESULT =====")

    if prediction == 0:
        print("Prediction: FAKE NEWS")
    else:
        print("Prediction: TRUE NEWS")

    print(f"Fake probability: {fake_probability:.2f}%")
    print(f"True probability: {true_probability:.2f}%")
    print(f"Prediction confidence: {confidence:.2f}%")

    # Extract important n-grams
    tfidf = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    features = tfidf.transform([news])
    feature_names = tfidf.get_feature_names_out()
    coefficients = classifier.coef_[0]

    # Calculate feature contributions
    contributions = features.toarray()[0] * coefficients

    # Find features supporting predicted class
    if prediction == 1:
        indices = np.argsort(contributions)[::-1]
    else:
        indices = np.argsort(contributions)

    print("\nImportant n-grams:")

    count = 0

    for index in indices:
        if features[0, index] > 0:
            contribution = contributions[index]

            if (prediction == 1 and contribution > 0) or \
               (prediction == 0 and contribution < 0):

                print(
                    f"{feature_names[index]} "
                    f"({abs(contribution):.4f})"
                )

                count += 1

                if count == 10:
                    break

    if count == 0:
        print("No strongly supporting n-grams found.")


# User input
news = input("\nPaste your news article: ")

predict_news(news)
