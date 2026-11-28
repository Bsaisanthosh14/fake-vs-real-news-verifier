"""Print a concise summary of the prepared news dataset."""

import argparse
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="?", type=Path,
        default=PROJECT_DIR / "dataset" / "cleaned_news.csv",
        help="CSV to inspect (defaults to dataset/cleaned_news.csv)",
    )
    args = parser.parse_args()
    data = pd.read_csv(args.csv)

    print(f"File: {args.csv}")
    print(f"Rows: {len(data):,}; columns: {len(data.columns)}")
    print("Columns:", ", ".join(data.columns))
    print("\nMissing values:")
    print(data.isna().sum().to_string())
    print(f"\nDuplicate rows: {data.duplicated().sum():,}")
    if "label" in data.columns:
        print("\nClass distribution (0 = FAKE, 1 = TRUE):")
        print(data["label"].value_counts(dropna=False).sort_index().to_string())
    print("\nSample rows:")
    print(data.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
