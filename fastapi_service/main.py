"""
WEC Power Predictor - FastAPI ML Service

Features:
- 49-WEC and 100-WEC Random Forest prediction
- CSV template download
- CSV validation before prediction
- Batch Total_Power prediction
- Integer record_id CRUD for API record CSV files
"""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse


# ---------------------------------------------------------------------
# Basic configuration
# ---------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wec_predictor")

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
TEMPLATES_DIR = BASE_DIR / "templates"
API_RECORDS_DIR = BASE_DIR / "data" / "api_records"

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_BATCH_ROWS = 2_000

VALID_LOCATIONS = {"Perth", "Sydney"}

MODEL_CONFIGS: dict[int, dict[str, Any]] = {
    49: {
        "name": "49 WEC model",
        "model_file": MODELS_DIR / "model_49_wec.joblib",
        "metrics_file": MODELS_DIR / "metrics_49_wec.json",
        "template_file": TEMPLATES_DIR / "template_49_wec.csv",
        "records_file": API_RECORDS_DIR / "df_49_api_records.csv",
    },
    100: {
        "name": "100 WEC model",
        "model_file": MODELS_DIR / "model_100_wec.joblib",
        "metrics_file": MODELS_DIR / "metrics_100_wec.json",
        "template_file": TEMPLATES_DIR / "template_100_wec.csv",
        "records_file": API_RECORDS_DIR / "df_100_api_records.csv",
    },
}

_model_cache: dict[int, Any] = {}
_metrics_cache: dict[int, dict[str, Any]] = {}

_model_lock = Lock()
_records_lock = Lock()


# ---------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------
app = FastAPI(
    title="WEC Power Predictor API",
    description=(
        "Leakage-aware Random Forest prediction API for "
        "49-WEC and 100-WEC wave farm layouts."
    ),
    version="2.0.0",
)

# Django frontend runs on port 8000
allowed_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://127.0.0.1:8000,http://localhost:8000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------
# General helper functions
# ---------------------------------------------------------------------
def validate_model_id(model_id: int) -> None:
    """Ensure model ID is either 49 or 100."""
    if model_id not in MODEL_CONFIGS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid model_id. Choose either 49 or 100.",
        )


def artifact_status(model_id: int) -> dict[str, bool]:
    """Return readiness status of model artifacts."""
    config = MODEL_CONFIGS[model_id]

    return {
        "model_file_exists": config["model_file"].is_file(),
        "metrics_file_exists": config["metrics_file"].is_file(),
        "template_file_exists": config["template_file"].is_file(),
        "api_records_file_exists": config["records_file"].is_file(),
    }


def get_metrics(model_id: int) -> dict[str, Any]:
    """Load metrics JSON safely and cache it."""
    validate_model_id(model_id)

    with _model_lock:
        if model_id not in _metrics_cache:
            metrics_path = MODEL_CONFIGS[model_id]["metrics_file"]

            if not metrics_path.is_file():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        f"Metrics file '{metrics_path.name}' was not found. "
                        "Run train_model.py first."
                    ),
                )

            with metrics_path.open("r", encoding="utf-8") as file:
                _metrics_cache[model_id] = json.load(file)

        return _metrics_cache[model_id]


def get_model(model_id: int) -> Any:
    """Load trained joblib pipeline safely and cache it."""
    validate_model_id(model_id)

    with _model_lock:
        if model_id not in _model_cache:
            model_path = MODEL_CONFIGS[model_id]["model_file"]

            if not model_path.is_file():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        f"Model file '{model_path.name}' was not found. "
                        "Run train_model.py first."
                    ),
                )

            logger.info("Loading %s", model_path.name)
            _model_cache[model_id] = joblib.load(model_path)

        return _model_cache[model_id]


def get_expected_columns(model_id: int) -> list[str]:
    """Read exact prediction input columns from metrics JSON."""
    metrics = get_metrics(model_id)
    feature_columns = metrics.get("feature_columns", [])

    if not feature_columns:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="feature_columns are missing from the metrics JSON file.",
        )

    return feature_columns


def format_power(watts: float) -> str:
    """Return readable power output."""
    if watts >= 1_000_000:
        return f"{watts:,.0f} W ({watts / 1_000_000:.2f} MW)"

    if watts >= 1_000:
        return f"{watts:,.0f} W ({watts / 1_000:.1f} kW)"

    return f"{watts:,.2f} W"


def dataframe_to_records(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe records."""
    return json.loads(dataframe.to_json(orient="records"))


async def read_uploaded_csv(file: UploadFile) -> pd.DataFrame:
    """Read and parse uploaded CSV safely."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV (.csv) files are accepted.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded CSV file is empty.",
        )

    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded CSV is too large. Maximum allowed size is 10 MB.",
        )

    try:
        dataframe = pd.read_csv(io.BytesIO(content))
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read CSV file: {error}",
        )

    if dataframe.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV contains no layout rows.",
        )

    if len(dataframe) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"CSV contains too many rows. Maximum allowed rows: {MAX_BATCH_ROWS}.",
        )

    return dataframe


# ---------------------------------------------------------------------
# Prediction CSV validation
# ---------------------------------------------------------------------
def validate_prediction_dataframe(
    dataframe: pd.DataFrame,
    model_id: int,
) -> dict[str, Any]:
    """
    Validate uploaded prediction CSV.

    The CSV must contain only the model feature columns.
    It must not contain Power columns, Total_Power, n_WEC, or record_id.
    """
    expected_columns = get_expected_columns(model_id)
    expected_set = set(expected_columns)

    columns = list(dataframe.columns)
    columns_set = set(columns)

    forbidden_columns = [
        column
        for column in columns
        if (
            column in {"Total_Power", "n_WEC", "record_id"}
            or (column.startswith("Power") and column[5:].isdigit())
        )
    ]

    if forbidden_columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Forbidden column(s) found: "
                f"{', '.join(forbidden_columns[:5])}. "
                "Do not upload Total_Power, n_WEC, record_id, or Power1...PowerN."
            ),
        )

    other_model_id = 100 if model_id == 49 else 49
    other_model_columns = get_expected_columns(other_model_id)

    if len(columns) == len(other_model_columns):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Model format mismatch. This file appears to match the "
                f"{other_model_id}-WEC template. Select model_id={other_model_id}."
            ),
        )

    missing_columns = [
        column for column in expected_columns
        if column not in columns_set
    ]

    unexpected_columns = [
        column for column in columns
        if column not in expected_set
    ]

    if missing_columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Missing {len(missing_columns)} required column(s): "
                f"{', '.join(missing_columns[:5])}"
            ),
        )

    if unexpected_columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unexpected column(s): {', '.join(unexpected_columns[:5])}. "
                "Download and use the official CSV template."
            ),
        )

    if len(columns) != len(expected_columns):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV contains duplicate or invalid column headers.",
        )

    # Exact feature order used by the trained model
    dataframe = dataframe[expected_columns].copy()

    # Validate Location
    dataframe["Location"] = (
        dataframe["Location"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    invalid_locations = sorted(
        set(dataframe["Location"]) - VALID_LOCATIONS
    )

    if invalid_locations:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid Location value(s): {invalid_locations}. "
                "Allowed values: Perth or Sydney."
            ),
        )

    # Validate numeric columns
    numeric_columns = [
        column for column in expected_columns
        if column != "Location"
    ]

    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

    missing_columns = dataframe.isna().sum()
    missing_columns = missing_columns[missing_columns > 0]

    if not missing_columns.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Missing, blank, or invalid values found in: "
                f"{', '.join(missing_columns.index[:5])}"
            ),
        )

    if not np.isfinite(dataframe[numeric_columns].to_numpy()).all():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV contains infinite or invalid numeric values.",
        )

    return {
        "dataframe": dataframe,
        "summary": {
            "valid": True,
            "row_count": len(dataframe),
            "wec_count": model_id,
            "feature_count": len(expected_columns),
            "detected_locations": sorted(dataframe["Location"].unique().tolist()),
        },
    }


def extract_coordinates(
    row: pd.Series,
    wec_count: int,
) -> list[dict[str, float]]:
    """Extract X/Y coordinates for frontend scatter graph."""
    coordinates = []

    for index in range(1, wec_count + 1):
        coordinates.append(
            {
                "id": index,
                "x": round(float(row[f"X{index}"]), 2),
                "y": round(float(row[f"Y{index}"]), 2),
            }
        )

    return coordinates


# ---------------------------------------------------------------------
# Health and model endpoints
# ---------------------------------------------------------------------
@app.get("/")
def api_root() -> dict[str, Any]:
    """Basic API information."""
    return {
        "service": "WEC Power Predictor API",
        "version": "2.0.0",
        "documentation": "/docs",
        "health_check": "/health",
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Check whether all required files are ready."""
    model_status = {
        str(model_id): artifact_status(model_id)
        for model_id in MODEL_CONFIGS
    }

    ready = all(
        item["model_file_exists"]
        and item["metrics_file_exists"]
        and item["template_file_exists"]
        for item in model_status.values()
    )

    return {
        "status": "healthy" if ready else "setup_incomplete",
        "models_ready": ready,
        "model_artifacts": model_status,
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    """List available model details and evaluation metrics."""
    available_models = []

    for model_id, config in MODEL_CONFIGS.items():
        artifacts = artifact_status(model_id)

        model_info: dict[str, Any] = {
            "model_id": model_id,
            "name": config["name"],
            "template_url": f"/api/template/{model_id}",
            "metrics_url": f"/api/model-metrics/{model_id}",
            "ready": (
                artifacts["model_file_exists"]
                and artifacts["metrics_file_exists"]
                and artifacts["template_file_exists"]
            ),
        }

        if artifacts["metrics_file_exists"]:
            metrics = get_metrics(model_id)

            model_info["feature_count"] = metrics.get("feature_count")
            model_info["holdout_metrics"] = {
                "r2": metrics.get("test_r2"),
                "mae": metrics.get("test_mae"),
                "rmse": metrics.get("test_rmse"),
                "mse": metrics.get("test_mse"),
            }

        available_models.append(model_info)

    return {
        "status": "success",
        "available_models": available_models,
    }


@app.get("/api/model-metrics/{model_id}")
def model_metrics(model_id: int) -> dict[str, Any]:
    """Return complete saved training metrics."""
    validate_model_id(model_id)

    return {
        "status": "success",
        "model_id": model_id,
        "metrics": get_metrics(model_id),
    }


@app.get("/api/template/{model_id}")
def download_template(model_id: int) -> FileResponse:
    """Download official user-upload CSV template."""
    validate_model_id(model_id)

    template_path = MODEL_CONFIGS[model_id]["template_file"]

    if not template_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Template file '{template_path.name}' was not found. "
                "Run train_model.py first."
            ),
        )

    return FileResponse(
        path=template_path,
        media_type="text/csv",
        filename=f"wec_template_{model_id}.csv",
    )


# ---------------------------------------------------------------------
# Prediction and validation endpoints
# ---------------------------------------------------------------------
@app.post("/api/validate-batch")
async def validate_batch(
    model_id: int = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Validate a prediction CSV without running the model."""
    validate_model_id(model_id)

    dataframe = await read_uploaded_csv(file)
    validation_result = validate_prediction_dataframe(dataframe, model_id)

    return {
        "status": "success",
        "message": "CSV validation passed.",
        "summary": validation_result["summary"],
    }


@app.post("/api/predict-batch")
async def predict_batch(
    model_id: int = Form(...),
    file: UploadFile = File(...),
    response_format: Literal["json", "csv"] = Query("json"),
) -> Any:
    """Predict Total_Power for every row in uploaded CSV."""
    validate_model_id(model_id)

    uploaded_dataframe = await read_uploaded_csv(file)

    validation_result = validate_prediction_dataframe(
        uploaded_dataframe,
        model_id,
    )

    dataframe = validation_result["dataframe"]
    validation_summary = validation_result["summary"]

    model = get_model(model_id)
    metrics = get_metrics(model_id)

    try:
        predictions = model.predict(dataframe)
    except Exception as error:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model prediction failed: {error}",
        )

    prediction_values = [round(float(value), 2) for value in predictions]

    # Return prediction CSV if requested
    if response_format == "csv":
        result_dataframe = dataframe.copy()
        result_dataframe["Predicted_Total_Power"] = prediction_values

        csv_output = io.StringIO()
        result_dataframe.to_csv(csv_output, index=False)

        return StreamingResponse(
            iter([csv_output.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": (
                    f"attachment; filename=wec_{model_id}_predictions.csv"
                )
            },
        )

    predictions_list = []

    for row_number, (prediction, (_, row)) in enumerate(
        zip(prediction_values, dataframe.iterrows()),
        start=1,
    ):
        predictions_list.append(
            {
                "row_number": row_number,
                "layout_id": row_number,
                "location": str(row["Location"]),
                "qW": round(float(row["qW"]), 4),
                "predicted_total_power": prediction,
                "predicted_power_watts": prediction,
                "predicted_power_formatted": format_power(prediction),
                "status": "success",
                "coordinates": extract_coordinates(row, model_id),
            }
        )

    prediction_array = np.array(prediction_values)

    return {
        "status": "success",
        "model_id": model_id,
        "model_selected": model_id,
        "filename": file.filename,
        "total_layouts": len(predictions_list),
        "detected_locations": validation_summary["detected_locations"],
        "summary": {
            "total_power_sum_watts": round(float(prediction_array.sum()), 2),
            "average_power_watts": round(float(prediction_array.mean()), 2),
            "min_power_watts": round(float(prediction_array.min()), 2),
            "max_power_watts": round(float(prediction_array.max()), 2),
        },
        "model_guidance": {
            "holdout_r2": metrics.get("test_r2"),
            "holdout_mae": metrics.get("test_mae"),
            "holdout_rmse": metrics.get("test_rmse"),
            "explanation": (
                f"{model_id}-WEC Random Forest model · "
                f"Typical error ±{float(metrics.get('test_mae', 0)):,.0f} W"
            ),
        },
        "predictions": predictions_list,
    }


# ---------------------------------------------------------------------
# API-record CSV CRUD helpers
# ---------------------------------------------------------------------
def get_records_path(model_id: int) -> Path:
    """Return API record CSV path for selected model."""
    validate_model_id(model_id)
    return MODEL_CONFIGS[model_id]["records_file"]


def load_records_dataframe(model_id: int) -> pd.DataFrame:
    """Load CSV records with record_id validation."""
    records_path = get_records_path(model_id)

    if not records_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"API record file '{records_path.name}' was not found. "
                "Run create_api_records.py first."
            ),
        )

    dataframe = pd.read_csv(records_path)

    if "record_id" not in dataframe.columns:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API record CSV does not contain record_id.",
        )

    dataframe["record_id"] = pd.to_numeric(
        dataframe["record_id"],
        errors="raise",
    ).astype(int)

    if dataframe["record_id"].duplicated().any():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API record CSV contains duplicate record_id values.",
        )

    return dataframe


def save_records_dataframe(
    dataframe: pd.DataFrame,
    model_id: int,
) -> None:
    """Save records atomically to avoid incomplete CSV writes."""
    records_path = get_records_path(model_id)
    records_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = records_path.with_suffix(".tmp.csv")

    dataframe.to_csv(temporary_path, index=False)
    temporary_path.replace(records_path)


def validate_record_payload(
    payload: dict[str, Any],
    expected_columns: list[str],
    partial: bool = False,
) -> None:
    """Validate JSON sent to API record CRUD endpoints."""
    if "record_id" in payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="record_id is created and controlled only by the API.",
        )

    payload_columns = set(payload.keys())
    expected_set = set(expected_columns)

    unexpected_columns = payload_columns - expected_set

    if unexpected_columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Unexpected field(s): "
                f"{', '.join(sorted(unexpected_columns)[:5])}"
            ),
        )

    if not partial:
        missing_columns = expected_set - payload_columns

        if missing_columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Missing required field(s): "
                    f"{', '.join(sorted(missing_columns)[:5])}"
                ),
            )


# ---------------------------------------------------------------------
# API-record CSV CRUD endpoints
# ---------------------------------------------------------------------
@app.get("/api/records/{model_id}")
def get_records(
    model_id: int,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=200),
) -> dict[str, Any]:
    """Read paginated records from indexed API CSV."""
    validate_model_id(model_id)

    with _records_lock:
        dataframe = load_records_dataframe(model_id)

    page = dataframe.iloc[offset: offset + limit]

    return {
        "status": "success",
        "model_id": model_id,
        "total_records": len(dataframe),
        "offset": offset,
        "limit": limit,
        "records": dataframe_to_records(page),
    }


@app.get("/api/records/{model_id}/{record_id}")
def get_one_record(model_id: int, record_id: int) -> dict[str, Any]:
    """Read one record by stable integer record_id."""
    validate_model_id(model_id)

    with _records_lock:
        dataframe = load_records_dataframe(model_id)

    record = dataframe[dataframe["record_id"] == record_id]

    if record.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"record_id {record_id} was not found.",
        )

    return {
        "status": "success",
        "record": dataframe_to_records(record)[0],
    }


@app.post("/api/records/{model_id}", status_code=status.HTTP_201_CREATED)
def create_record(
    model_id: int,
    payload: dict[str, Any] = Body(...),
) -> dict[str, Any]:
    """Create a new API record with next integer record_id."""
    validate_model_id(model_id)

    with _records_lock:
        dataframe = load_records_dataframe(model_id)

        writable_columns = [
            column for column in dataframe.columns
            if column != "record_id"
        ]

        validate_record_payload(
            payload=payload,
            expected_columns=writable_columns,
            partial=False,
        )

        next_record_id = (
            int(dataframe["record_id"].max()) + 1
            if not dataframe.empty
            else 1
        )

        new_record = {
            "record_id": next_record_id,
            **{column: payload[column] for column in writable_columns},
        }

        new_dataframe = pd.DataFrame(
            [new_record],
            columns=dataframe.columns,
        )

        dataframe = pd.concat(
            [dataframe, new_dataframe],
            ignore_index=True,
        )

        save_records_dataframe(dataframe, model_id)

    return {
        "status": "success",
        "message": "Record created successfully.",
        "record": new_record,
    }


@app.put("/api/records/{model_id}/{record_id}")
def replace_record(
    model_id: int,
    record_id: int,
    payload: dict[str, Any] = Body(...),
) -> dict[str, Any]:
    """Completely replace one existing API record."""
    validate_model_id(model_id)

    with _records_lock:
        dataframe = load_records_dataframe(model_id)

        row_indexes = dataframe.index[
            dataframe["record_id"] == record_id
        ].tolist()

        if not row_indexes:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"record_id {record_id} was not found.",
            )

        writable_columns = [
            column for column in dataframe.columns
            if column != "record_id"
        ]

        validate_record_payload(
            payload=payload,
            expected_columns=writable_columns,
            partial=False,
        )

        row_index = row_indexes[0]

        for column in writable_columns:
            dataframe.at[row_index, column] = payload[column]

        save_records_dataframe(dataframe, model_id)

    return {
        "status": "success",
        "message": "Record replaced successfully.",
        "record_id": record_id,
    }


@app.patch("/api/records/{model_id}/{record_id}")
def update_record(
    model_id: int,
    record_id: int,
    payload: dict[str, Any] = Body(...),
) -> dict[str, Any]:
    """Partially update one API record without changing record_id."""
    validate_model_id(model_id)

    with _records_lock:
        dataframe = load_records_dataframe(model_id)

        row_indexes = dataframe.index[
            dataframe["record_id"] == record_id
        ].tolist()

        if not row_indexes:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"record_id {record_id} was not found.",
            )

        writable_columns = [
            column for column in dataframe.columns
            if column != "record_id"
        ]

        validate_record_payload(
            payload=payload,
            expected_columns=writable_columns,
            partial=True,
        )

        row_index = row_indexes[0]

        for column, value in payload.items():
            dataframe.at[row_index, column] = value

        save_records_dataframe(dataframe, model_id)

    return {
        "status": "success",
        "message": "Record updated successfully.",
        "record_id": record_id,
    }


@app.delete("/api/records/{model_id}/{record_id}")
def delete_record(model_id: int, record_id: int) -> dict[str, Any]:
    """Delete one record. Remaining IDs are never renumbered."""
    validate_model_id(model_id)

    with _records_lock:
        dataframe = load_records_dataframe(model_id)

        matching_records = dataframe[
            dataframe["record_id"] == record_id
        ]

        if matching_records.empty:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"record_id {record_id} was not found.",
            )

        dataframe = dataframe[
            dataframe["record_id"] != record_id
        ].copy()

        save_records_dataframe(dataframe, model_id)

    return {
        "status": "success",
        "message": f"record_id {record_id} was deleted successfully.",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8001,
        reload=True,
    )