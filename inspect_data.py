import pandas as pd
fake = pd.read_csv("/Users/bsaisanthosh/Downloads/archive/Fake.csv")
true = pd.read_csv("/Users/bsaisanthosh/Downloads/archive/True.csv")
print("FAKE DATASET:", fake.shape)
print("TRUE DATASET:", true.shape)

print("\nColumns:")
print(fake.columns.tolist())

print("\nFAKE MISSING VALUES:")
print(fake.isnull().sum())

print("\nTRUE MISSING VALUES:")
print(true.isnull().sum())

print("\nFake duplicates:", fake.duplicated().sum())
print("True duplicates:", true.duplicated().sum())

print("\nFAKE SAMPLE:")
print(fake.head())

print("\nTRUE SAMPLE:")
print(true.head())