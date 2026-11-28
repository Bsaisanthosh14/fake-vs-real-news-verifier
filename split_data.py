"""Show a reproducible, stratified train/test split of the prepared dataset."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="?", type=Path,
        default=PROJECT_DIR / "dataset" / "cleaned_news.csv",
    )
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    required = {"content", "label"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data["label"]
    )
    print(f"Training samples: {len(train):,}")
    print(f"Testing samples: {len(test):,}")
    print("\nTraining class distribution:")
    print(train["label"].value_counts(normalize=True).sort_index().to_string())
    print("\nTesting class distribution:")
    print(test["label"].value_counts(normalize=True).sort_index().to_string())


if __name__ == "__main__":
    main()
