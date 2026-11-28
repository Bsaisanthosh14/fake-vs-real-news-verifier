from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parent

# 1. Load dataset
data = pd.read_csv(PROJECT_DIR / "dataset" / "cleaned_news.csv")
required_columns = {"content", "label"}
missing_columns = required_columns - set(data.columns)
if missing_columns:
    raise ValueError(
        "Dataset is missing required columns: " + ", ".join(sorted(missing_columns))
    )
if data["content"].isna().any() or data["label"].isna().any():
    raise ValueError("Dataset content and label columns cannot contain missing values.")

X = data["content"]
y = data["label"]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Create complete ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )),

    ("classifier", LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        random_state=42
    ))
])

# 4. Train model
print("Training model...")

model.fit(X_train, y_train)

print("Training completed!")

# 5. Predict testing data
y_pred = model.predict(X_test)

# 6. Evaluate model
print("\nMODEL EVALUATION")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Fake", "True"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. Save complete pipeline
model_path = PROJECT_DIR / "news_pipeline.pkl"
joblib.dump(model, model_path)

print(f"\nModel saved to {model_path}")
