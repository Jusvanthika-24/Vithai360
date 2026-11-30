import pandas as pd
import pickle
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ================= PATHS =================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "datasets",
    "crop_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ================= LOAD DATA =================

df = pd.read_csv(DATA_PATH)

print("\n========== CSV COLUMNS ==========")
print(df.columns.tolist())
print("=================================")

# ================= DATASET VALIDATION =================

required_columns = [
    "soil",
    "season",
    "location",
    "crop"
]

# Remove spaces from column names
df.columns = df.columns.str.strip().str.lower()

print("\n========== DATASET VALIDATION ==========")

# Check required columns
for col in required_columns:
    if col not in df.columns:
        raise Exception(f"❌ Missing Column: {col}")

print("✅ Required Columns Found")

# Missing values check
missing_values = df.isnull().sum().sum()

if missing_values > 0:
    print(f"⚠ Missing Values Found: {missing_values}")
else:
    print("✅ No Missing Values")

# Duplicate check
duplicate_rows = df.duplicated().sum()

print(f"📊 Duplicate Rows Found: {duplicate_rows}")

# Remove duplicates
df = df.drop_duplicates()

print("✅ Duplicate Rows Removed")
print("✅ Dataset Validation Passed")
print("========================================")

# ================= CLEAN =================

for col in ["soil", "season", "location", "crop"]:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

# ================= ENCODERS =================

soil_encoder = LabelEncoder()
season_encoder = LabelEncoder()
location_encoder = LabelEncoder()
crop_encoder = LabelEncoder()

df["soil"] = soil_encoder.fit_transform(df["soil"])
df["season"] = season_encoder.fit_transform(df["season"])
df["location"] = location_encoder.fit_transform(df["location"])
df["crop"] = crop_encoder.fit_transform(df["crop"])

# ================= FEATURES =================

X = df[
    [
        "soil",
        "season",
        "location"
    ]
]

y = df["crop"]

print("\nTraining Columns:")
print(X.columns.tolist())

# ================= TRAIN TEST SPLIT =================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ================= MODEL =================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    random_state=42
)

model.fit(X_train, y_train)

# ================= ACCURACY =================

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print(f"\n🎯 Accuracy: {accuracy * 100:.2f}%")

# ================= SAVE =================

pickle.dump(
    model,
    open(os.path.join(MODEL_DIR, "model.pkl"), "wb")
)

pickle.dump(
    soil_encoder,
    open(os.path.join(MODEL_DIR, "soil_encoder.pkl"), "wb")
)

pickle.dump(
    season_encoder,
    open(os.path.join(MODEL_DIR, "season_encoder.pkl"), "wb")
)

pickle.dump(
    location_encoder,
    open(os.path.join(MODEL_DIR, "location_encoder.pkl"), "wb")
)

pickle.dump(
    crop_encoder,
    open(os.path.join(MODEL_DIR, "crop_encoder.pkl"), "wb")
)

print("\n✅ Model Saved Successfully")

print("\n========== VALIDATION REPORT ==========")
print("Dataset Rows :", len(df))
print("Duplicate Rows Removed :", duplicate_rows)
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Validation Status : PASSED")
print("=======================================")