import pandas as pd
from pathlib import Path

fake = pd.read_csv("/Users/bsaisanthosh/Downloads/archive/Fake.csv")
true = pd.read_csv("/Users/bsaisanthosh/Downloads/archive/True.csv")

fake = fake.drop_duplicates()
true = true.drop_duplicates()

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true], ignore_index=True)

print("Final dataset shape:", data.shape)

print("\nClass distribution:")
print(data["label"].value_counts())


output_path = Path(__file__).resolve().parent / "dataset" / "cleaned_news.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
data.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
data["content"] = (
    data["title"].fillna("") + " " +
    data["text"].fillna("")
)
# Combine title and article body
data["content"] = (
    data["title"].fillna("") + " " +
    data["text"].fillna("")
)

# Save AFTER creating content
data.to_csv("cleaned_news.csv", index=False)

print("Final shape:", data.shape)
print("Columns:", data.columns.tolist())
print(data["content"].head())