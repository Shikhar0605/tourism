# data_registration.py
# Step 1 of the pipeline: register the RAW dataset that is versioned in the GitHub repository.
# Validates the file and records a manifest (rows, columns, MD5 hash) so every run is traceable.
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_FILE = DATA_DIR / "tourism.csv"
MANIFEST = DATA_DIR / "data_manifest.json"

EXPECTED_COLUMNS = {
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch", "Occupation",
    "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore", "OwnCar",
    "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
}

if not RAW_FILE.exists():
    sys.exit(f"Raw data not found: {RAW_FILE}. Commit tourism.csv to tourism_project/data/.")

df = pd.read_csv(RAW_FILE)
missing = EXPECTED_COLUMNS - set(df.columns)
if missing:
    sys.exit(f"tourism.csv is missing expected columns: {sorted(missing)}")

md5 = hashlib.md5(RAW_FILE.read_bytes()).hexdigest()
manifest = {
    "file": RAW_FILE.name,
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1]),
    "md5": md5,
    "target_rate": round(float(df["ProdTaken"].mean()), 4),
    "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
MANIFEST.write_text(json.dumps(manifest, indent=2))
print(f"Registered {RAW_FILE.name}: {manifest['rows']} rows x {manifest['columns']} columns | md5 {md5}")
print(f"Manifest written -> {MANIFEST}")
