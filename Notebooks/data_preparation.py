import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 1. Define paths
DATA_PATH = Path("Data/Raw/engine_data.csv")
OUTPUT_DIR = Path("Data/Processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load dataset & clip coolant temp @ 96
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
# Clip Coolant temperature at 96
df["Coolant temp"] = df["Coolant temp"].clip(upper=96)


if df.isnull().sum().any():
    raise ValueError("Dataset contains missing values.")

X = df.drop(columns=["Engine Condition"])
y = df["Engine Condition"]


# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(
    X_train_scaled, columns=X.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled, columns=X.columns
)


# 5. Save processed datasets
X_train_scaled.to_csv(
    OUTPUT_DIR / "X_train_scaled.csv", index=False
)

X_test_scaled.to_csv(
    OUTPUT_DIR / "X_test_scaled.csv", index=False
)

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv", index=False
)

y_test.to_csv(
    OUTPUT_DIR / "y_test.csv", index=False
)


# 6. Save fitted scaler
joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")


print("\nData preparation completed successfully!")
print("Training features:", X_train_scaled.shape)
print("Testing features:", X_test_scaled.shape)
print("Train data ", X_train_scaled.head())

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(file)
