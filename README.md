# Wave Energy Farm Power Prediction

A two-service machine learning web application for predicting total wave farm power output (`Total_Power`, in Watts) for 49-WEC and 100-WEC Wave Energy Converter layouts across **Perth** and **Sydney** wave climates.

## Project Overview

The project separates the user-facing web application and persistence layer from the machine learning inference service:

```text
Browser (Client)
  │
  │  GET /, POST /api/validate-batch/, POST /api/predict-batch/, GET /api/template/<id>/
  ▼
Django Web App (Port 8000, django_app/)
  ├─ Serves HTML/CSS/JS UI and CSRF protection
  ├─ Stores PredictionBatch, LayoutInput, PredictionOutput in SQLite
  └─ Proxies inference & template requests over HTTP (requests)
       │
       ▼
FastAPI ML Service (Port 8001, fastapi_service/)
  ├─ Validates CSV schemas, locations, and numeric constraints
  ├─ Loads trained scikit-learn RandomForestRegressor pipelines:
  │    • model_49_wec.joblib  (49 WECs, 109 input features)
  │    • model_100_wec.joblib (100 WECs, 211 input features)
  └─ Predicts Total_Power and exposes CRUD endpoints for API record CSVs
```

- **Target variable**: `Total_Power` (total wave energy farm power output in Watts).
- **Models**: Two leakage-aware `RandomForestRegressor` scikit-learn pipelines trained without `Power1`–`PowerN`, `n_WEC`, or `record_id`.
- **Licensing**: No `LICENSE` file is included yet; you can choose and add one later.

## Project Structure

```text
Wave_Energy_Farm_Power_Prediction/
├── .env.example                            # Optional environment variables read by the services
├── .gitignore                              # Git ignore rules for Python, Django, SQLite, and media
├── README.md                               # Project documentation and setup guide
├── fastapi_service/                        # FastAPI ML inference microservice (port 8001)
│   ├── main.py                             # FastAPI app, validation, prediction, and CSV record CRUD API
│   ├── train_model.py                      # Script to retrain 49-WEC and 100-WEC models and export artifacts
│   ├── create_api_records.py               # Script to build indexed API record CSVs with record_id
│   ├── requirements.txt                    # Python dependencies for FastAPI ML service
│   ├── ARCHITECTURE_AND_BUILD_PROCESS.md   # Legacy architecture notes from original development
│   ├── data/
│   │   ├── raw/
│   │   │   ├── df_49_featured.csv          # Raw 49-WEC training dataset (15,752 rows, 160 columns)
│   │   │   └── df_100_featured.csv         # Raw 100-WEC training dataset (3,971 rows, 313 columns)
│   │   └── api_records/
│   │       ├── df_49_api_records.csv       # 49-WEC dataset indexed with record_id for CRUD API
│   │       └── df_100_api_records.csv      # 100-WEC dataset indexed with record_id for CRUD API
│   ├── models/
│   │   ├── model_49_wec.joblib             # Trained 49-WEC scikit-learn pipeline
│   │   ├── metrics_49_wec.json             # 49-WEC feature list, CV metrics, and holdout test metrics
│   │   ├── model_100_wec.joblib            # Trained 100-WEC scikit-learn pipeline
│   │   └── metrics_100_wec.json            # 100-WEC feature list, CV metrics, and holdout test metrics
│   ├── samples/
│   │   ├── demo_batch_49.csv               # Sample 12-row layout CSV for the 49-WEC model
│   │   └── demo_batch_100.csv              # Sample 12-row layout CSV for the 100-WEC model
│   └── templates/
│       ├── template_49_wec.csv             # Official 49-WEC CSV template (109 feature columns)
│       └── template_100_wec.csv            # Official 100-WEC CSV template (211 feature columns)
└── django_app/                             # Django web UI and SQLite history backend (port 8000)
    ├── manage.py                           # Django management entry point
    ├── requirements.txt                    # Direct pinned dependencies for Django web app
    ├── backend/
    │   ├── __init__.py
    │   ├── asgi.py                         # ASGI entry point
    │   ├── settings.py                     # Django configuration (SQLite, media, FastAPI proxy URL)
    │   ├── urls.py                         # Root URL routing (admin and wec_predictor)
    │   └── wsgi.py                         # WSGI entry point
    └── wec_predictor/
        ├── __init__.py
        ├── admin.py                        # Django admin module (no models registered)
        ├── apps.py                         # App configuration
        ├── models.py                       # PredictionBatch, LayoutInput, PredictionOutput models
        ├── tests.py                        # Placeholder Django test file
        ├── urls.py                         # Web UI and proxy API routes
        ├── views.py                        # Home view, FastAPI proxy views, and SQLite batch persistence
        ├── migrations/
        │   ├── __init__.py
        │   └── 0001_initial.py             # Initial database schema migration
        ├── static/
        │   ├── app.js                      # Frontend workflow, validation, canvas plot, and CSV export
        │   ├── style.css                   # Coastal ocean-themed UI styles
        │   ├── wec-beach-bg.jpg            # Background image asset
        │   └── samples/
        │       ├── demo_batch_49.csv       # Copy of 49-WEC sample CSV
        │       └── demo_batch_100.csv      # Copy of 100-WEC sample CSV
        └── templates/
            └── index.html                  # Single-page web UI template
```

## 1. Environment Setup

- **Supported OS**: Windows (verified on Windows with PowerShell). macOS/Linux equivalents are included below but marked `(not tested)`.
- **Python version**: `Python 3.14.7` (verified in both working environments).
- **Prerequisites**:
  - Install Python 3.14.7 from [python.org](https://www.python.org/downloads/) (check "Add python.exe to PATH" on Windows).
  - Install Git from [git-scm.com](https://git-scm.com/downloads).

Verify tools and clone the repository:

```powershell
python --version
git --version
git clone https://github.com/Mayank99j/Wave_Energy_Farm_Power_Prediction.git
cd Wave_Energy_Farm_Power_Prediction
```

Create **two separate virtual environments**—one for `fastapi_service` and one for `django_app`:

### Windows (PowerShell)

```powershell
# 1. FastAPI virtual environment
cd fastapi_service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
cd ..

# 2. Django virtual environment (in a second PowerShell terminal, or after deactivating)
cd django_app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
cd ..
```

### macOS / Linux (not tested)

```bash
# 1. FastAPI virtual environment (not tested)
cd fastapi_service
python3 -m venv .venv
source .venv/bin/activate
cd ..

# 2. Django virtual environment (not tested)
cd django_app
python3 -m venv .venv
source .venv/bin/activate
cd ..
```

## 2. Dependencies

Install dependencies inside each activated virtual environment:

```powershell
# In Terminal 1 (with fastapi_service\.venv active)
cd fastapi_service
pip install -r requirements.txt

# In Terminal 2 (with django_app\.venv active)
cd django_app
pip install -r requirements.txt
```

### Main Packages

#### `fastapi_service/requirements.txt` (existing bounds; verified versions from working environment)

| Package | Requirement | Verified Working Version | Purpose |
|---|---|---|---|
| `fastapi` | `>=0.100.0` | `0.142.2` | ML inference and CSV CRUD REST API framework |
| `uvicorn[standard]` | `>=0.23.0` | `0.54.0` | ASGI server serving the FastAPI app |
| `pandas` | `>=2.0.0` | `3.0.6` | CSV parsing, schema checks, and DataFrame preparation |
| `scikit-learn` | `>=1.3.0` | `1.9.1` | Pipeline preprocessing and `RandomForestRegressor` execution/training |
| `joblib` | `>=1.3.0` | `1.6.0` | Loading and saving `.joblib` model pipelines |
| `numpy` | *(transitive via pandas/scikit-learn)* | `2.5.3` | Finite-value validation and prediction summary math |
| `python-multipart` | `>=0.0.9` | `0.0.32` | Multipart form/CSV file upload parsing (`Form`, `UploadFile`) |
| `httpx` | `>=0.25.0` | `0.28.1` | HTTP client listed in `requirements.txt` |
| `Django` | `>=5.0.0` | — | Listed in existing `fastapi_service/requirements.txt` |
| `requests` | `>=2.31.0` | — | Listed in existing `fastapi_service/requirements.txt` |
| `pytest` | `>=8.0.0` | — | Listed in existing `fastapi_service/requirements.txt` |

#### `django_app/requirements.txt` (pinned direct dependencies)

| Package | Pinned Version | Purpose |
|---|---|---|
| `Django` | `6.1.3` | Web framework, templates, static files, and SQLite ORM |
| `pandas` | `3.1.0` | Parsing uploaded CSV rows before storing `LayoutInput` records (`numpy` installed transitively) |
| `requests` | `2.34.2` | Proxying health, model, template, validation, and prediction HTTP requests to FastAPI |

## 3. Execution Steps

Run both services in separate terminals from the repository root.

1. **Terminal 1 — Start the FastAPI ML service (Port 8001)**

   ```powershell
   cd fastapi_service
   .\.venv\Scripts\Activate.ps1
   uvicorn main:app --reload --port 8001
   ```

2. **Verify FastAPI readiness**

   Open `http://127.0.0.1:8001/health` or run in another terminal:

   ```powershell
   Invoke-RestMethod http://127.0.0.1:8001/health
   ```

   Confirm `"status": "healthy"` and `"models_ready": true`.

3. **Terminal 2 — Apply Django migrations and start the Django web server (Port 8000)**

   ```powershell
   cd django_app
   .\.venv\Scripts\Activate.ps1
   python manage.py migrate
   python manage.py runserver
   ```

4. **Service URLs**

   | Service | URL | Description |
   |---|---|---|
   | Django Web UI | `http://127.0.0.1:8000/` | Main interactive WEC prediction web app |
   | Django Health Proxy | `http://127.0.0.1:8000/api/health/` | Proxied FastAPI readiness status |
   | Django Admin | `http://127.0.0.1:8000/admin/` | Django admin interface |
   | FastAPI Root | `http://127.0.0.1:8001/` | Service metadata JSON |
   | FastAPI Health | `http://127.0.0.1:8001/health` | Model artifact readiness JSON |
   | FastAPI Swagger Docs | `http://127.0.0.1:8001/docs` | Interactive OpenAPI / Swagger documentation |

5. **Web UI User Flow**

   1. Open `http://127.0.0.1:8000/` and verify the top-right indicator shows **Prediction service online**.
   2. Choose **49 WEC** (109 features) or **100 WEC** (211 features).
   3. Optionally click **Download 49-WEC template** or **Download 100-WEC template** to inspect the expected column layout.
   4. Upload a layout CSV using drag-and-drop or **Browse CSV**. Django proxies the file to FastAPI (`POST /api/validate-batch/`) and displays row count, feature count, detected locations, and validation status.
   5. Click **Predict with 49-WEC model** (or **Predict with 100-WEC model**) to run batch inference (`POST /api/predict-batch/`) and save the batch to Django's SQLite database (`db.sqlite3`) and `media/uploaded_csv/`.
   6. Click any row in **Batch results** to inspect its WEC coordinate scatter plot, then click **Download CSV** to export `wec_49_predictions.csv` or `wec_100_predictions.csv`.

6. **Sample Files to Try**

   - **49-WEC sample (12 rows, 109 features)**: `fastapi_service/samples/demo_batch_49.csv` (identical copy in `django_app/wec_predictor/static/samples/demo_batch_49.csv`)
   - **100-WEC sample (12 rows, 211 features)**: `fastapi_service/samples/demo_batch_100.csv` (identical copy in `django_app/wec_predictor/static/samples/demo_batch_100.csv`)

7. **Stopping the Servers**

   Press `Ctrl+C` in both Terminal 1 and Terminal 2, then run `deactivate` in each terminal to exit the virtual environments.

8. **Retraining Models (Optional)**

   From `fastapi_service` (with `fastapi_service\.venv` activated):

   ```powershell
   python train_model.py
   ```

   This reads `data/raw/df_49_featured.csv` and `data/raw/df_100_featured.csv`, runs 5-fold cross-validation + 20% holdout evaluation, refits on all rows, and writes `models/model_*_wec.joblib`, `models/metrics_*_wec.json`, and header-only CSV files to `templates/template_*_wec.csv`.

## Configuration

Neither service automatically loads a `.env` file via `python-dotenv`. To override an environment-driven setting, export it in your shell before starting the server. See `.env.example` for the two environment variables actually read by the code.

| Setting | Location | Default | Environment-Driven? | Notes |
|---|---|---|---|---|
| `ALLOWED_ORIGINS` | `fastapi_service/main.py` | `http://127.0.0.1:8000,http://localhost:8000` | Yes (`os.getenv`) | Comma-separated CORS origins |
| `FASTAPI_SERVICE_URL` | `django_app/backend/settings.py` | `http://127.0.0.1:8001` | Yes (`os.getenv`) | FastAPI base URL used by Django proxy views |
| `SECRET_KEY` | `django_app/backend/settings.py` | `django-insecure-...` placeholder | No (hard-coded) | Development placeholder key |
| `DEBUG` | `django_app/backend/settings.py` | `True` | No (hard-coded) | Development debug mode |
| `ALLOWED_HOSTS` | `django_app/backend/settings.py` | `["127.0.0.1", "localhost"]` | No (hard-coded) | Allowed HTTP host headers |
| `DATABASES` | `django_app/backend/settings.py` | SQLite (`db.sqlite3`) | No (hard-coded) | Created locally when migrating |
| `MEDIA_ROOT` / `MEDIA_URL` | `django_app/backend/settings.py` | `media/` / `media/` | No (hard-coded) | Stores uploaded CSVs in `media/uploaded_csv/` |
| `FASTAPI_TIMEOUT_SECONDS` | `django_app/backend/settings.py` | `60` | No (hard-coded) | HTTP timeout for validate/predict calls |
| `MAX_UPLOAD_SIZE_BYTES` | `fastapi_service/main.py`, `django_app/wec_predictor/views.py` | `10485760` (10 MB) | No (hard-coded) | Max CSV upload size |
| `MAX_BATCH_ROWS` | `fastapi_service/main.py` | `2000` | No (hard-coded) | Max CSV rows per request |
| `uvicorn.run` host/port | `fastapi_service/main.py` (`__main__`) | `127.0.0.1` / `8001` | No (hard-coded) | Overridden when passing `--host`/`--port` to `uvicorn` CLI |

## API Reference

All endpoints below are defined in `fastapi_service/main.py`.

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Basic API metadata |
| `GET` | `/health` | Readiness status of model, metrics, template, and API record files |
| `GET` | `/api/models` | Available models (`49`, `100`), feature counts, and holdout metrics |
| `GET` | `/api/model-metrics/{model_id}` | Full training, CV, and holdout metrics JSON for `49` or `100` |
| `GET` | `/api/template/{model_id}` | Download CSV template (`wec_template_{model_id}.csv`) |
| `POST` | `/api/validate-batch` | Validate multipart form `model_id` (`49` or `100`) and `file` (`.csv`) |
| `POST` | `/api/predict-batch` | Predict `Total_Power` (`?response_format=json` default, or `csv`) |
| `GET` | `/api/records/{model_id}` | Paginated records from `data/api_records/` (`offset`, `limit`) |
| `GET` | `/api/records/{model_id}/{record_id}` | Fetch one record by integer `record_id` |
| `POST` | `/api/records/{model_id}` | Create a new record (API assigns next `record_id`) |
| `PUT` | `/api/records/{model_id}/{record_id}` | Replace all writable fields of an existing record |
| `PATCH` | `/api/records/{model_id}/{record_id}` | Partially update an existing record |
| `DELETE` | `/api/records/{model_id}/{record_id}` | Delete a record by `record_id` (remaining IDs not renumbered) |

Django also exposes matching same-origin proxy endpoints in `django_app/wec_predictor/urls.py`: `GET /`, `GET /api/health/`, `GET /api/models/`, `GET /api/model-metrics/<model_id>/`, `GET /api/template/<model_id>/`, `POST /api/validate-batch/`, and `POST /api/predict-batch/`.

### Example Requests and Responses

**Health Check (`GET /health`)**

```powershell
curl.exe -s http://127.0.0.1:8001/health
```

```json
{
  "status": "healthy",
  "models_ready": true,
  "model_artifacts": {
    "49": {
      "model_file_exists": true,
      "metrics_file_exists": true,
      "template_file_exists": true,
      "api_records_file_exists": true
    },
    "100": {
      "model_file_exists": true,
      "metrics_file_exists": true,
      "template_file_exists": true,
      "api_records_file_exists": true
    }
  }
}
```

**Batch Prediction (`POST /api/predict-batch`, run from the repository root)**

```powershell
curl.exe -s -X POST http://127.0.0.1:8001/api/predict-batch -F "model_id=49" -F "file=@fastapi_service/samples/demo_batch_49.csv"
```

```json
{
  "status": "success",
  "model_id": 49,
  "model_selected": 49,
  "filename": "demo_batch_49.csv",
  "total_layouts": 12,
  "detected_locations": ["Perth", "Sydney"],
  "summary": {
    "total_power_sum_watts": 47754383.96,
    "average_power_watts": 3979532.0,
    "min_power_watts": 3600380.47,
    "max_power_watts": 4135458.15
  },
  "model_guidance": {
    "holdout_r2": 0.990218365652143,
    "holdout_mae": 9194.9956968312,
    "holdout_rmse": 11858.60984393,
    "explanation": "49-WEC Random Forest model · Typical error ±9,195 W"
  },
  "predictions": [
    {
      "row_number": 1,
      "layout_id": 1,
      "location": "Perth",
      "qW": 0.86,
      "predicted_total_power": 4046779.13,
      "predicted_power_watts": 4046779.13,
      "predicted_power_formatted": "4,046,779 W (4.05 MW)",
      "status": "success",
      "coordinates": [
        {"id": 1, "x": 200.0, "y": 0.0}
      ]
    }
  ]
}
```
*(In the actual response, `predictions` contains all 12 items and `coordinates` contains all 49 `{id, x, y}` entries per layout.)*

## Troubleshooting

*(No separate setup report file was present in the workspace; the items below are derived from the error handlers and configuration in the source code.)*

| Issue | Likely Cause | Resolution |
|---|---|---|
| UI shows `Prediction service offline` or Django returns HTTP `503` | FastAPI is not running on `FASTAPI_SERVICE_URL` (`http://127.0.0.1:8001`) | Start FastAPI from `fastapi_service`: `uvicorn main:app --reload --port 8001` |
| `/health` returns `"models_ready": false` or endpoints return HTTP `503`/`404` | Missing `.joblib`, `metrics_*.json`, or `template_*_wec.csv` | Run `python train_model.py` inside `fastapi_service` |
| `/api/records/{model_id}` returns HTTP `404` | Missing `data/api_records/df_*_api_records.csv` | Run `python create_api_records.py` inside `fastapi_service` |
| Validation/prediction returns HTTP `400` (`Model format mismatch`) | Uploaded 49-WEC CSV with `model_id=100` (or vice versa) | Select the matching model (`49` for 109 columns, `100` for 211 columns) |
| Validation/prediction returns HTTP `400` (`Forbidden column(s) found`) | CSV includes `Total_Power`, `Power1...PowerN`, `n_WEC`, or `record_id` | Remove target/leakage/ID columns or download the official template |
| Validation/prediction returns HTTP `400` (`Invalid Location value(s)`) | `Location` contains values other than `Perth` or `Sydney` | Ensure every row's `Location` is `Perth` or `Sydney` |
| Upload rejected with HTTP `400` (`too many rows`) or `413` | CSV exceeds `2,000` rows or `10 MB` | Split the CSV into smaller batches |
| Django `OperationalError: no such table` on prediction | Database migrations not applied | Run `python manage.py migrate` inside `django_app` |
| Port `8000` or `8001` already in use | Another process or previous server instance is bound to the port | Stop your running server before starting a new one, or override the port and `FASTAPI_SERVICE_URL` |

## Data and Model Notes

- **Included artifacts**: All model `.joblib` files (`model_49_wec.joblib` at ~44.73 MiB / 46.90 MB; `model_100_wec.joblib` at ~11.95 MiB / 12.53 MB), metrics JSON files, CSV templates, sample batches, `data/raw/` CSVs, and `data/api_records/` CSVs are under 50 MB individually and are included directly in the repository.
- **Excluded runtime/local artifacts**: Virtual environments (`.venv/`, `api/`, `back/`), `__pycache__/`, `*.pyc`, `db.sqlite3`, `media/`, `uploaded_csv/`, `.env`, `.vscode/`, and `*.log` are excluded by `.gitignore`. Running `python manage.py migrate` creates a fresh local `db.sqlite3`.
- **Template files note**: The committed `fastapi_service/templates/template_49_wec.csv` and `template_100_wec.csv` contain 3 sample rows in addition to the header; re-running `python train_model.py` regenerates those two template files as header-only CSVs (0 data rows).
- **Verified Model Metrics** (from `fastapi_service/models/metrics_49_wec.json` and `metrics_100_wec.json`):

| Metric | 49-WEC Model (`df_49_featured.csv`) | 100-WEC Model (`df_100_featured.csv`) |
|---|---|---|
| Dataset rows | `15,752` | `3,971` |
| Input features | `109` (`X1..Y49`, `qW`, `Location`, 9 layout geometry features) | `211` (`X1..Y100`, `qW`, `Location`, 9 layout geometry features) |
| Algorithm | `RandomForestRegressor` (`n_estimators=500`, `max_features=0.8`, `min_samples_leaf=4`, `min_samples_split=4`, `random_state=42`) | `RandomForestRegressor` (`n_estimators=500`, `max_features=0.8`, `min_samples_leaf=4`, `min_samples_split=4`, `random_state=42`) |
| 5-Fold CV R² (Train Split 80%) | `0.99026` (train R²: `0.99693`) | `0.98231` (train R²: `0.99455`) |
| 5-Fold CV MAE / RMSE | `9,358.61 W` / `11,896.09 W` | `19,675.69 W` / `25,935.64 W` |
| Holdout Test R² (20%) | `0.99022` | `0.98473` |
| Holdout Test MAE / RMSE | `9,195.00 W` / `11,858.61 W` | `19,259.18 W` / `24,512.92 W` |
| Holdout Test MSE | `140,626,627.43` | `600,883,123.20` |

## Known Limitations

- **Development-only Django settings**: `django_app/backend/settings.py` hard-codes `DEBUG = True`, a `django-insecure-` placeholder `SECRET_KEY`, and `ALLOWED_HOSTS = ["127.0.0.1", "localhost"]`.
- **No automated test suite**: `django_app/wec_predictor/tests.py` is an empty placeholder, and `fastapi_service` contains no `pytest` test files despite `pytest>=8.0.0` in `requirements.txt` and references in `ARCHITECTURE_AND_BUILD_PROCESS.md`.
- **Outdated legacy architecture document**: `fastapi_service/ARCHITECTURE_AND_BUILD_PROCESS.md` describes an older single-folder structure (`wec_backend/`, `predictor/`, `web_templates/`) and 26 `pytest` tests that do not reflect the split `fastapi_service/` + `django_app/` layout.
- **Monolithic FastAPI module**: `fastapi_service/main.py` (973 lines) combines app setup, validation, ML prediction, and CSV CRUD endpoints in a single file.
- **CSV-backed CRUD persistence**: `/api/records/{model_id}` endpoints rewrite the full `df_*_api_records.csv` file in place on writes (`POST`/`PUT`/`PATCH`/`DELETE`), which is suitable for local demos rather than concurrent multi-worker production writes.
- **Environment file loading**: Neither service uses `python-dotenv` to auto-load `.env` files; environment variables must be exported in the shell.
- **External font stylesheet**: `django_app/wec_predictor/templates/index.html` references Google Fonts (`fonts.googleapis.com`), falling back to system sans-serif fonts when offline.
