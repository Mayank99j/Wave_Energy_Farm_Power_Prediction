"""Django web layer for the WEC Power Predictor.

Django serves the web interface, stores successful upload history, and proxies
requests to FastAPI. FastAPI remains the only service loading joblib models.
"""

from __future__ import annotations

import os
from io import BytesIO
from typing import Any

import pandas as pd
import requests

from django.conf import settings
from django.core.files.base import ContentFile
from django.db import transaction
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

from .models import LayoutInput, PredictionBatch, PredictionOutput


FASTAPI_BASE_URL = settings.FASTAPI_SERVICE_URL.rstrip("/")
FASTAPI_TIMEOUT = settings.FASTAPI_TIMEOUT_SECONDS
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024


@ensure_csrf_cookie
def home(request):
    """Render the web application and ensure the CSRF cookie exists."""
    return render(request, "index.html")


def json_safe_row(row: pd.Series) -> dict[str, Any]:
    """Convert Pandas and NumPy values to JSONField-compatible values."""
    result: dict[str, Any] = {}
    for column, value in row.items():
        if pd.isna(value):
            result[column] = None
        elif hasattr(value, "item"):
            result[column] = value.item()
        else:
            result[column] = value
    return result


def response_json(response: requests.Response) -> dict[str, Any]:
    """Return a safe error payload if FastAPI unexpectedly returns non-JSON."""
    try:
        return response.json()
    except ValueError:
        return {"detail": "The FastAPI service returned an invalid response."}


def service_unavailable(error: Exception) -> JsonResponse:
    """Return the same useful message for connection and timeout failures."""
    return JsonResponse(
        {
            "detail": (
                "The FastAPI model service is unavailable. Start it with: "
                "python -m uvicorn main:app --reload --port 8001"
            ),
            "technical_detail": str(error),
        },
        status=503,
    )


def get_model_id(request) -> str | None:
    """Accept model_id; model_type is retained briefly for older clients."""
    model_id = request.POST.get("model_id") or request.POST.get("model_type")
    return model_id if model_id in {"49", "100"} else None


def get_uploaded_file(request):
    uploaded_file = request.FILES.get("file")
    if not uploaded_file:
        return None, JsonResponse({"detail": "Upload a CSV file."}, status=400)
    if not uploaded_file.name.lower().endswith(".csv"):
        return None, JsonResponse({"detail": "Only CSV (.csv) files are supported."}, status=400)
    if uploaded_file.size > MAX_UPLOAD_SIZE_BYTES:
        return None, JsonResponse({"detail": "Maximum CSV upload size is 10 MB."}, status=400)
    return uploaded_file, None


@require_GET
def health_proxy(request) -> JsonResponse:
    """Expose FastAPI readiness through the same Django origin."""
    try:
        response = requests.get(f"{FASTAPI_BASE_URL}/health", timeout=10)
    except requests.RequestException as error:
        return service_unavailable(error)
    return JsonResponse(response_json(response), status=response.status_code)


@require_GET
def models_proxy(request) -> JsonResponse:
    """Expose available model metadata through Django."""
    try:
        response = requests.get(f"{FASTAPI_BASE_URL}/api/models", timeout=10)
    except requests.RequestException as error:
        return service_unavailable(error)
    return JsonResponse(response_json(response), status=response.status_code)


@require_GET
def metrics_proxy(request, model_id: int) -> JsonResponse:
    """Expose full metrics for one selected model."""
    if model_id not in (49, 100):
        return JsonResponse({"detail": "model_id must be 49 or 100."}, status=400)
    try:
        response = requests.get(
            f"{FASTAPI_BASE_URL}/api/model-metrics/{model_id}",
            timeout=10,
        )
    except requests.RequestException as error:
        return service_unavailable(error)
    return JsonResponse(response_json(response), status=response.status_code)


@require_GET
def download_template(request, model_id: int) -> HttpResponse:
    """Download the current template from FastAPI, avoiding stale Django copies."""
    if model_id not in (49, 100):
        return JsonResponse({"detail": "model_id must be 49 or 100."}, status=400)
    try:
        response = requests.get(
            f"{FASTAPI_BASE_URL}/api/template/{model_id}",
            timeout=20,
        )
    except requests.RequestException as error:
        return service_unavailable(error)
    if not response.ok:
        return JsonResponse(response_json(response), status=response.status_code)

    return HttpResponse(
        response.content,
        content_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="wec_template_{model_id}.csv"'
        },
    )


@require_POST
def validate_batch(request) -> JsonResponse:
    """Validate the selected CSV with FastAPI before prediction."""
    model_id = get_model_id(request)
    if not model_id:
        return JsonResponse({"detail": "Select the 49-WEC or 100-WEC model."}, status=400)

    uploaded_file, error_response = get_uploaded_file(request)
    if error_response:
        return error_response

    file_bytes = uploaded_file.read()
    try:
        response = requests.post(
            f"{FASTAPI_BASE_URL}/api/validate-batch",
            data={"model_id": model_id},
            files={
                "file": (
                    os.path.basename(uploaded_file.name),
                    file_bytes,
                    uploaded_file.content_type or "text/csv",
                )
            },
            timeout=FASTAPI_TIMEOUT,
        )
    except requests.RequestException as error:
        return service_unavailable(error)
    return JsonResponse(response_json(response), status=response.status_code)


def save_successful_prediction(
    model_id: str,
    file_name: str,
    file_bytes: bytes,
    input_dataframe: pd.DataFrame,
    api_result: dict[str, Any],
) -> int:
    """Store successful input rows and outputs after FastAPI has predicted them."""
    predictions = {
        int(item["row_number"]): item
        for item in api_result.get("predictions", [])
        if item.get("row_number") is not None
    }

    with transaction.atomic():
        batch = PredictionBatch.objects.create(
            model_type=model_id,
            uploaded_file=ContentFile(file_bytes, name=file_name),
            total_rows=len(input_dataframe),
        )

        LayoutInput.objects.bulk_create(
            [
                LayoutInput(
                    batch=batch,
                    row_number=row_number,
                    input_data=json_safe_row(row),
                    location=str(row.get("Location", "")),
                    q_w=float(row["qW"]) if "qW" in row else None,
                )
                for row_number, (_, row) in enumerate(input_dataframe.iterrows(), start=1)
            ]
        )

        inputs = LayoutInput.objects.filter(batch=batch).order_by("row_number")
        outputs = []
        for layout_input in inputs:
            prediction = predictions.get(layout_input.row_number)
            if prediction is None:
                outputs.append(
                    PredictionOutput(
                        layout_input=layout_input,
                        status="failed",
                        error_message="FastAPI did not return a prediction for this row.",
                    )
                )
            else:
                outputs.append(
                    PredictionOutput(
                        layout_input=layout_input,
                        predicted_total_power=float(prediction["predicted_total_power"]),
                        status="success",
                    )
                )
        PredictionOutput.objects.bulk_create(outputs)

    return batch.id


@require_POST
def predict_batch(request) -> JsonResponse:
    """Run FastAPI inference, then save successful batch history in SQLite."""
    model_id = get_model_id(request)
    if not model_id:
        return JsonResponse({"detail": "Select the 49-WEC or 100-WEC model."}, status=400)

    uploaded_file, error_response = get_uploaded_file(request)
    if error_response:
        return error_response

    file_bytes = uploaded_file.read()
    file_name = os.path.basename(uploaded_file.name)

    try:
        input_dataframe = pd.read_csv(BytesIO(file_bytes))
    except Exception:
        return JsonResponse({"detail": "The uploaded file could not be read as CSV."}, status=400)

    if input_dataframe.empty:
        return JsonResponse({"detail": "CSV contains no layout rows."}, status=400)

    try:
        response = requests.post(
            f"{FASTAPI_BASE_URL}/api/predict-batch",
            data={"model_id": model_id},
            files={
                "file": (
                    file_name,
                    file_bytes,
                    uploaded_file.content_type or "text/csv",
                )
            },
            timeout=FASTAPI_TIMEOUT,
        )
    except requests.RequestException as error:
        return service_unavailable(error)

    api_result = response_json(response)
    if not response.ok:
        return JsonResponse(api_result, status=response.status_code)

    try:
        batch_id = save_successful_prediction(
            model_id=model_id,
            file_name=file_name,
            file_bytes=file_bytes,
            input_dataframe=input_dataframe,
            api_result=api_result,
        )
    except (KeyError, TypeError, ValueError) as error:
        return JsonResponse(
            {"detail": f"FastAPI response could not be stored: {error}"},
            status=500,
        )

    # Retain coordinates, metrics and summary for the graph-driven UI.
    api_result["batch_id"] = batch_id
    api_result["stored_in_database"] = True
    return JsonResponse(api_result)
