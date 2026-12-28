"""Credit risk classification modelling for Assignment Part 2.

Run this script from any folder with:
    python credit_risk_modelling.py

The cleaned CSV in this folder should be the latest output from Part 1.
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Load and inspect the cleaned dataset
SCRIPT_FOLDER = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_FOLDER / "credit_risk_cleaned.csv"  # synced from Part 1
TARGET = "loan_status"
RANDOM_STATE = 42

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH}. Place credit_risk_cleaned.csv beside this script."
    )

data = pd.read_csv(DATA_PATH)
if TARGET not in data.columns:
    raise ValueError(f"The dataset must contain target column {TARGET!r}.")
if data[TARGET].isna().any():
    raise ValueError("The target column contains missing values.")

X = data.drop(columns=[TARGET])
y = data[TARGET]
if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
    raise ValueError("All predictor columns must be numeric. Check the Part 1 cleaned dataset.")
if y.nunique() < 2:
    raise ValueError("Classification requires at least two target classes.")

print(f"Dataset: {len(data):,} rows, {data.shape[1]} columns")
print("Target counts:")
print(y.value_counts().sort_index().to_string())

# 2. Split 70% training, 15% validation, and 15% testing.
# Stratification preserves the class balance in each partition.
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=y,
)

validation_fraction_of_remaining = 0.15 / 0.85
X_train, X_validation, y_train, y_validation = train_test_split(
    X_train_val,
    y_train_val,
    test_size=validation_fraction_of_remaining,
    random_state=RANDOM_STATE,
    stratify=y_train_val,
)

print("\nSplit sizes:")
for name, labels in [
    ("Training", y_train),
    ("Validation", y_validation),
    ("Testing", y_test),
]:
    print(f"{name:10} {len(labels):,} rows ({len(labels) / len(data):.1%})")

# 3. Define classifiers covered in Chapter 5.
# KNN uses a scaler fitted only on the training data because it compares distances.
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        random_state=RANDOM_STATE,
    ),
    "K-Nearest Neighbors (k=5)": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5),
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}


def evaluate_classifier(model, features, labels):
    """Calculate accuracy, class 1 precision, and confusion matrix."""
    predictions = model.predict(features)
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, pos_label=1, zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return accuracy, precision, matrix


def show_evaluation(name, scores, matrix):
    """Print metrics and a labelled confusion matrix."""
    accuracy, precision = scores
    print(f"\n{name}")
    print(f"Accuracy:            {accuracy:.4f}")
    print(f"Precision (class 1): {precision:.4f}")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    ).to_string())


# 4. Train on training data and compare validation results.
validation_rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    accuracy, precision, matrix = evaluate_classifier(
        model, X_validation, y_validation
    )
    validation_rows.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision (class 1)": precision,
    })
    show_evaluation(name + " — validation", (accuracy, precision), matrix)

validation_results = pd.DataFrame(validation_rows).sort_values(
    "Accuracy", ascending=False
).reset_index(drop=True)
print("\nValidation comparison:")
print(validation_results.to_string(index=False, formatters={
    "Accuracy": "{:.4f}".format,
    "Precision (class 1)": "{:.4f}".format,
}))

# 5. Final evaluation on the held-out test data.
# Do not change model settings based on these test results.
test_rows = []
for name, model in models.items():
    accuracy, precision, matrix = evaluate_classifier(model, X_test, y_test)
    test_rows.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision (class 1)": precision,
    })
    show_evaluation(name + " — test", (accuracy, precision), matrix)

test_results = pd.DataFrame(test_rows).sort_values(
    "Accuracy", ascending=False
).reset_index(drop=True)
print("\nFinal test comparison:")
print(test_results.to_string(index=False, formatters={
    "Accuracy": "{:.4f}".format,
    "Precision (class 1)": "{:.4f}".format,
}))
