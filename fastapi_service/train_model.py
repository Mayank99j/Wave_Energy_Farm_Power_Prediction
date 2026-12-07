"""
Train leakage-aware Random Forest models for WEC Total_Power prediction.

Input:
    data/raw/df_49_featured.csv
    data/raw/df_100_featured.csv

Output:
    models/model_49_wec.joblib
    models/metrics_49_wec.json
    models/model_100_wec.joblib
    models/metrics_100_wec.json
    templates/template_49_wec.csv
    templates/template_100_wec.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"
TEMPLATES_DIR = BASE_DIR / "templates"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------
TARGET_COLUMN = "Total_Power"
LOCATION_COLUMN = "Location"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

RF_PARAMETERS = {
    "n_estimators": 500,
    "max_features": 0.80,
    "min_samples_leaf": 4,
    "min_samples_split": 4,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

DATASETS = {
    49: {
        "input_file": RAW_DATA_DIR / "df_49_featured.csv",
        "model_file": MODELS_DIR / "model_49_wec.joblib",
        "metrics_file": MODELS_DIR / "metrics_49_wec.json",
        "template_file": TEMPLATES_DIR / "template_49_wec.csv",
    },
    100: {
        "input_file": RAW_DATA_DIR / "df_100_featured.csv",
        "model_file": MODELS_DIR / "model_100_wec.joblib",
        "metrics_file": MODELS_DIR / "metrics_100_wec.json",
        "template_file": TEMPLATES_DIR / "template_100_wec.csv",
    },
}


def read_csv_safely(file_path: Path) -> pd.DataFrame:
    """Read CSV and reject duplicate headers before Pandas changes their names."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    with file_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        headers = next(csv.reader(csv_file))

    duplicate_headers = sorted(
        {column for column in headers if headers.count(column) > 1}
    )

    if duplicate_headers:
        raise ValueError(
            f"Duplicate CSV columns found in {file_path.name}: {duplicate_headers}"
        )

    return pd.read_csv(file_path)


def validate_schema(df: pd.DataFrame, wec_count: int, file_name: str) -> None:
    """Validate that the raw dataset has the expected WEC schema."""
    required_columns = {TARGET_COLUMN, LOCATION_COLUMN, "qW", "n_WEC"}

    coordinate_columns = {
        column
        for index in range(1, wec_count + 1)
        for column in (f"X{index}", f"Y{index}")
    }

    power_columns = {f"Power{index}" for index in range(1, wec_count + 1)}

    missing_required = required_columns - set(df.columns)
    missing_coordinates = coordinate_columns - set(df.columns)
    missing_power_columns = power_columns - set(df.columns)

    if missing_required:
        raise ValueError(
            f"{file_name}: missing required columns: {sorted(missing_required)}"
        )

    if missing_coordinates:
        raise ValueError(
            f"{file_name}: missing coordinate columns: "
            f"{sorted(missing_coordinates)[:10]}"
        )

    if missing_power_columns:
        raise ValueError(
            f"{file_name}: missing individual Power columns: "
            f"{sorted(missing_power_columns)[:10]}"
        )

    if df.empty:
        raise ValueError(f"{file_name}: dataset contains no rows.")

    if df.columns.str.startswith("Unnamed:").any():
        raise ValueError(
            f"{file_name}: unwanted CSV index column found. "
            "Remove the Unnamed column before training."
        )

    if "record_id" in df.columns:
        raise ValueError(
            f"{file_name}: record_id must not be present in raw training data."
        )

    # n_WEC must be fixed for its own dataset
    unique_wec_counts = set(pd.to_numeric(df["n_WEC"], errors="coerce").dropna())

    if unique_wec_counts != {wec_count}:
        raise ValueError(
            f"{file_name}: n_WEC must contain only {wec_count}. "
            f"Found: {sorted(unique_wec_counts)}"
        )


def prepare_training_data(
    df: pd.DataFrame,
    wec_count: int,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], list[str]]:
    """
    Build leakage-free feature matrix.

    Excluded:
      - Total_Power: target
      - Power1...PowerN: leakage columns
      - n_WEC: constant per dataset
      - record_id: identifier, never an ML feature
    """
    all_power_columns = [
        column
        for column in df.columns
        if column.startswith("Power") and column[5:].isdigit()
    ]

    excluded_columns = [
        TARGET_COLUMN,
        "n_WEC",
        "record_id",
        *all_power_columns,
    ]

    feature_columns = [
        column for column in df.columns
        if column not in excluded_columns
    ]

    expected_feature_count = 109 if wec_count == 49 else 211

    if len(feature_columns) != expected_feature_count:
        raise ValueError(
            f"{wec_count}-WEC model should have {expected_feature_count} "
            f"input features, but found {len(feature_columns)}."
        )

    X = df[feature_columns].copy()
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

    if y.isna().any() or not np.isfinite(y).all():
        raise ValueError(f"{TARGET_COLUMN} has missing or invalid values.")

    # Location is the only allowed categorical feature
    categorical_columns = [LOCATION_COLUMN]

    if LOCATION_COLUMN not in feature_columns:
        raise ValueError("Location must be included as a model feature.")

    numeric_columns = [
        column for column in feature_columns
        if column not in categorical_columns
    ]

    # Validate Location
    X[LOCATION_COLUMN] = X[LOCATION_COLUMN].astype(str).str.strip().str.title()

    valid_locations = {"Perth", "Sydney"}
    invalid_locations = set(X[LOCATION_COLUMN]) - valid_locations

    if invalid_locations:
        raise ValueError(
            f"Invalid Location values: {sorted(invalid_locations)}. "
            "Only Perth and Sydney are allowed."
        )

    # Validate all numerical model inputs
    for column in numeric_columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    missing_values = X.isna().sum()
    missing_columns = missing_values[missing_values > 0]

    if not missing_columns.empty:
        raise ValueError(
            "Missing values found in model features: "
            f"{list(missing_columns.index[:10])}"
        )

    if not np.isfinite(X[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Numeric model features contain NaN or infinite values.")

    return X, y, feature_columns, numeric_columns, excluded_columns


def build_pipeline(numeric_columns: list[str]) -> Pipeline:
    """Build preprocessing + RandomForest pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                numeric_columns,
            ),
            (
                "location",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                [LOCATION_COLUMN],
            ),
        ],
        remainder="drop",
    )

    model = RandomForestRegressor(**RF_PARAMETERS)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def metric_values(y_true: pd.Series, predictions: np.ndarray) -> dict:
    """Calculate regression metrics."""
    mse = mean_squared_error(y_true, predictions)

    return {
        "mse": float(mse),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, predictions)),
    }


def train_one_model(wec_count: int, config: dict) -> dict:
    """Train, evaluate, save one WEC model and its metadata."""
    print(f"\n{'=' * 65}")
    print(f"Training {wec_count}-WEC Random Forest model")
    print(f"{'=' * 65}")

    input_file = config["input_file"]
    df = read_csv_safely(input_file)

    validate_schema(df, wec_count, input_file.name)

    X, y, feature_columns, numeric_columns, excluded_columns = (
        prepare_training_data(df, wec_count)
    )

    # Keep Perth/Sydney distribution similar in train and holdout data
    stratify_values = X[LOCATION_COLUMN] if X[LOCATION_COLUMN].nunique() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_values,
    )

    pipeline = build_pipeline(numeric_columns)

    # 5-fold validation is done only on training data.
    # It avoids using holdout data while choosing/evaluating the model.
    cv = KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
    }

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1,
    )

    # Fit on train split and evaluate once on unseen holdout rows
    pipeline.fit(X_train, y_train)
    holdout_predictions = pipeline.predict(X_test)
    holdout_metrics = metric_values(y_test, holdout_predictions)

    # Refit on the complete raw dataset for final production model
    final_pipeline = build_pipeline(numeric_columns)
    final_pipeline.fit(X, y)

    # Save final Random Forest pipeline
    joblib.dump(final_pipeline, config["model_file"], compress=3)

    # Generate clean header-only upload template
    pd.DataFrame(columns=feature_columns).to_csv(
        config["template_file"],
        index=False,
    )

    cv_mse = float(-np.mean(cv_results["test_mse"]))
    cv_mae = float(-np.mean(cv_results["test_mae"]))

    metrics = {
        "target": TARGET_COLUMN,
        "source_dataset": input_file.name,
        "rows": int(len(df)),
        "wec_count": wec_count,
        "feature_count": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": [LOCATION_COLUMN],
        "excluded_for_leakage": excluded_columns,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "validation": f"{CV_FOLDS}-fold cross-validation on training data",
        "model_type": "RandomForestRegressor",
        "model_parameters": RF_PARAMETERS,
        "cv_mse": cv_mse,
        "cv_mae": cv_mae,
        "cv_rmse": float(np.sqrt(cv_mse)),
        "cv_r2": float(np.mean(cv_results["test_r2"])),
        "cv_train_r2": float(np.mean(cv_results["train_r2"])),
        "test_mse": holdout_metrics["mse"],
        "test_mae": holdout_metrics["mae"],
        "test_rmse": holdout_metrics["rmse"],
        "test_r2": holdout_metrics["r2"],
    }

    with config["metrics_file"].open("w", encoding="utf-8") as metrics_output:
        json.dump(metrics, metrics_output, indent=2)

    print(f"Rows used:        {len(df):,}")
    print(f"Input features:   {len(feature_columns)}")
    print(f"Holdout MAE:      {metrics['test_mae']:,.2f}")
    print(f"Holdout RMSE:     {metrics['test_rmse']:,.2f}")
    print(f"Holdout R²:       {metrics['test_r2']:.5f}")
    print(f"Saved model:      {config['model_file'].name}")
    print(f"Saved metrics:    {config['metrics_file'].name}")
    print(f"Saved template:   {config['template_file'].name}")

    return metrics


def main() -> None:
    """Train both WEC models."""
    all_metrics = {}

    for wec_count, config in DATASETS.items():
        all_metrics[wec_count] = train_one_model(wec_count, config)

    print(f"\n{'=' * 65}")
    print("Training completed successfully.")
    print(f"{'=' * 65}")

    for wec_count, metrics in all_metrics.items():
        print(
            f"{wec_count}-WEC | "
            f"R²: {metrics['test_r2']:.5f} | "
            f"MAE: {metrics['test_mae']:,.2f} | "
            f"RMSE: {metrics['test_rmse']:,.2f}"
        )


if __name__ == "__main__":
    main()