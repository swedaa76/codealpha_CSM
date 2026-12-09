import joblib
import pandas as pd
from pathlib import Path
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

print("CREDIT SCORING MODEL")
print("--------------------")

# Download dataset
dataset = fetch_ucirepo(id=350)

X = dataset.data.features.copy()
y = dataset.data.targets.copy()

# Rename columns
column_names = {
    "X1": "credit_limit",
    "X2": "sex",
    "X3": "education",
    "X4": "marriage",
    "X5": "age",
    "X6": "pay_status_sep",
    "X7": "pay_status_aug",
    "X8": "pay_status_jul",
    "X9": "pay_status_jun",
    "X10": "pay_status_may",
    "X11": "pay_status_apr",
    "X12": "bill_amount_sep",
    "X13": "bill_amount_aug",
    "X14": "bill_amount_jul",
    "X15": "bill_amount_jun",
    "X16": "bill_amount_may",
    "X17": "bill_amount_apr",
    "X18": "payment_sep",
    "X19": "payment_aug",
    "X20": "payment_jul",
    "X21": "payment_jun",
    "X22": "payment_may",
    "X23": "payment_apr"
}

X.rename(columns=column_names, inplace=True)

# Add target column
X["default_next_month"] = y.iloc[:, 0].astype(int)

# Save dataset
Path("data").mkdir(exist_ok=True)
X.to_csv("data/credit_card_default.csv", index=False)

print("\nDataset saved successfully!")
print("Total Records:", X.shape[0])
print("Total Columns:", X.shape[1])

print("\nUpdated Column Names:")
print(X.columns.tolist())

print("\nDataset saved at: data/credit_card_default.csv")

# Data Quality Check

print("\n--- DATA QUALITY CHECK ---")

# Check missing values
print("\nMissing Values:")
print(X.isnull().sum().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(X.duplicated().sum())

# Check target distribution
print("\nCustomer Default Distribution:")
print(X["default_next_month"].value_counts())

# Check percentage
print("\nDefault Percentage:")
print(X["default_next_month"].value_counts(normalize=True) * 100)

X_data = X.drop("default_next_month", axis=1)
y_data = X["default_next_month"]

X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data,
    test_size=0.2,
    random_state=42,
    stratify=y_data
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Train Logistic Regression Model

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000)
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")
print(classification_report(y_test, y_pred))

print("\nLogistic Regression Model Trained Successfully!")
joblib.dump(model, "models/credit_scoring_model.pkl")

print("Model saved successfully!")