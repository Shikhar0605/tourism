# prep.py
# Step 2 of the pipeline: load the registered raw data, clean it and split it
# into train / test sets (saved locally; passed on as a CI artifact in GitHub Actions).
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
TARGET = "ProdTaken"
RANDOM_STATE = 42

# ------------------------------------------------------------------ load raw data
raw_path = DATA_DIR / "tourism.csv"
df = pd.read_csv(raw_path)
print(f"Loaded raw data: {raw_path}")
print("Raw shape:", df.shape)

# ------------------------------------------------------------------ cleaning
# 1. Duplicate check on the RAW rows (CustomerID still present). Two different customers can share
#    identical attribute values, so duplicates are judged BEFORE the identifier is dropped.
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Exact duplicate records removed: {n_before - len(df)}")

# 2. Drop the pandas index column and the unique identifier (no predictive value)
df = df.drop(columns=[c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns])

# 3. Fix inconsistent category labels
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

# 4. Designation is a 1-to-1 mapping of ProductPitched (Basic<->Executive, Deluxe<->Manager, ...)
#    -> keep ProductPitched only, to avoid duplicated information
if "Designation" in df.columns:
    df = df.drop(columns="Designation")

# 5. Report remaining missing values (imputation happens inside the model pipeline,
#    so the exact same logic is applied at training time and at inference time)
print("Missing values left:", int(df.isnull().sum().sum()))

# ------------------------------------------------------------------ split
X = df.drop(columns=TARGET)
y = df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"Train: {Xtrain.shape}  Test: {Xtest.shape}")
print(f"Purchase rate - train: {ytrain.mean():.3f} | test: {ytest.mean():.3f}")

files = {"Xtrain.csv": Xtrain, "Xtest.csv": Xtest, "ytrain.csv": ytrain, "ytest.csv": ytest}
for name, obj in files.items():
    obj.to_csv(DATA_DIR / name, index=False)
print("Saved splits locally in:", DATA_DIR)
