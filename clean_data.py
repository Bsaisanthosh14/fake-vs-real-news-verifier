"""Combine the Kaggle Fake.csv and True.csv files into a training dataset."""

import argparse
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent


def prepare_dataset(fake_path, true_path, output_path):
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)

    for name, frame in (("Fake.csv", fake), ("True.csv", true)):
        missing = {"title", "text"} - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}")

    fake["label"] = 0
    true["label"] = 1
    data = pd.concat([fake, true], ignore_index=True)
    data = data.drop_duplicates(subset=["title", "text"])
    title = data["title"].fillna("").astype(str).str.strip()
    text = data["text"].fillna("").astype(str).str.strip()
    data["content"] = title + " " + text
    data["content"] = data["content"].str.strip()
    data = data.loc[data["content"].ne(""), ["content", "label"]]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", type=Path, default=PROJECT_DIR / "dataset" / "Fake.csv")
    parser.add_argument("--true", type=Path, default=PROJECT_DIR / "dataset" / "True.csv")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_DIR / "dataset" / "cleaned_news.csv"
    )
    args = parser.parse_args()

    data = prepare_dataset(args.fake, args.true, args.output)
    print(f"Saved {len(data):,} articles to {args.output}")
    print("Class distribution (0 = FAKE, 1 = TRUE):")
    print(data["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
