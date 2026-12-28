"""Reusable preprocessing functions for the credit risk assignment."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


TARGET_COLUMN = "loan_status"


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Read a CSV file and return a copy with duplicate rows removed."""
    data = pd.read_csv(file_path)
    return data.drop_duplicates().reset_index(drop=True)


def build_preprocessor(data: pd.DataFrame) -> ColumnTransformer:
    """Build imputing and encoding steps for predictors only."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' was not found.")

    features = data.drop(columns=[TARGET_COLUMN])
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()

    numeric_steps = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]
    )
    categorical_steps = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numeric_steps, numeric_columns),
            ("categorical", categorical_steps, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Impute and scale numeric predictors, encode categories, and preserve loan_status."""
    if data.empty:
        raise ValueError("The dataset is empty.")
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' was not found.")

    cleaned = data.drop_duplicates().reset_index(drop=True)
    if cleaned[TARGET_COLUMN].isna().any():
        raise ValueError("The target column contains missing values; resolve these before modelling.")

    X = cleaned.drop(columns=[TARGET_COLUMN])
    y = cleaned[TARGET_COLUMN].reset_index(drop=True)
    transformer = build_preprocessor(cleaned)
    values = transformer.fit_transform(X)
    feature_names = transformer.get_feature_names_out()

    features = pd.DataFrame(values, columns=feature_names, index=cleaned.index)
    features = features.apply(pd.to_numeric, errors="raise")
    result = pd.concat([features, y.rename(TARGET_COLUMN)], axis=1)
    return result


def save_clean_dataset(data: pd.DataFrame, output_path: str | Path) -> Path:
    """Write the cleaned table to CSV and return its path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return output_path
