# WEC Power Predictor: Django + FastAPI Integrated Project

An integrated Machine Learning web application predicting **Total Power Output** for Wave Energy Converter (WEC) farm layouts (49-WEC and 100-WEC configurations) across Perth and Sydney ocean wave climates.

---

## 1. System Architecture

The project cleanly decouples web serving from ML inference:
- **Django (Port 8000)**: Serves the coastal HTML/CSS/JavaScript web interface, handles CSRF security, and provides an API proxy (`/api/predict-batch/`).
- **FastAPI (Port 8001)**: Dedicated high-performance ML inference microservice that validates layout CSV schemas and executes scikit-learn Random Forest regression pipelines.

```
                    Browser (Client)
                           │
             ┌─────────────┴─────────────┐
             │                           │
       GET / (HTML/CSS/JS)       POST /api/predict-batch/
             │                           │
             ▼                           ▼
     Django Backend (Port 8000) ────► Proxy to FastAPI (Port 8001)
                                                 │
                                                 ▼
                                     Scikit-learn Pipelines
                                     - model_49_wec.joblib
                                     - model_100_wec.joblib
```

---

## 2. Directory Structure

```
wec-power-predictor/
├── main.py                     # FastAPI ML microservice (Port 8001)
├── manage.py                   # Django management utility (Port 8000)
├── requirements.txt            # Project dependencies
│
├── wec_backend/                # Django project package
│   ├── __init__.py
│   ├── settings.py             # Django settings (No DB, static & template paths)
│   ├── urls.py                 # Root URL configuration
│   ├── asgi.py
│   └── wsgi.py
│
├── predictor/                  # Django predictor app
│   ├── __init__.py
│   ├── apps.py
│   ├── views.py                # Web page view + FastAPI proxy view
│   └── urls.py                 # App URL patterns
│
├── models/                     # ML model artifacts
│   ├── model_49_wec.joblib     # 49-WEC trained pipeline (109 features)
│   ├── metrics_49_wec.json     # 49-WEC holdout metrics (R² 0.980)
│   ├── model_100_wec.joblib    # 100-WEC trained pipeline (211 features)
│   └── metrics_100_wec.json    # 100-WEC holdout metrics (R² 0.985)
│
├── templates/                  # ML CSV templates only
│   ├── template_49_wec.csv     # 109 non-leaky input features
│   └── template_100_wec.csv    # 211 non-leaky input features
│
├── web_templates/              # Django HTML templates
│   └── index.html              # Single page interface with CSRF token
│
└── static/                     # Static assets
    ├── style.css               # Coastal ocean theme stylesheet
    └── app.js                  # Frontend client (CSRF, canvas scatter plot, batch table)
```

---

## 3. How to Run the Servers

### Terminal 1: Start FastAPI ML Service (Port 8001)

```powershell
uvicorn main:app --reload --port 8001
```
*FastAPI Interactive API Documentation:* **`http://127.0.0.1:8001/docs`**

### Terminal 2: Start Django Web Backend (Port 8000)

```powershell
python manage.py runserver
```

### Open the Application
Open your browser and navigate to:
**`http://127.0.0.1:8000/`**

---

## 4. Key Endpoints

### Django Endpoints (Port 8000)
- `GET /` — Serves the main web interface (`web_templates/index.html`).
- `POST /api/predict-batch/` — Receives `model_id` (49 or 100) and `file`, and proxies the request to FastAPI (`http://127.0.0.1:8001/api/predict-batch`).
- `GET /api/template/<int:model_id>/` — Downloads the 49-WEC or 100-WEC CSV template.
- `GET /api/models/` — Returns model metadata and specifications.

### FastAPI Endpoints (Port 8001)
- `GET /api/models` — Available models, required feature counts, and holdout metrics.
- `GET /api/template/49` — 49-WEC template CSV (109 columns).
- `GET /api/template/100` — 100-WEC template CSV (211 columns).
- `GET /api/model-metrics/49` — Evaluation metrics for 49-WEC model.
- `GET /api/model-metrics/100` — Evaluation metrics for 100-WEC model.
- `POST /api/predict-batch` — Batch inference endpoint returning predictions and spatial coordinates.

---

## 5. Automated Tests

Run all 26 unit, integration, system, and Django proxy tests:

```powershell
pytest
```
