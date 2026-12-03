# Greater Bay Area Travel Choice Recommender

![Tests](https://github.com/Anon-tokyo123/Greater-Bay-Area-Travel-Choice-Recommender/actions/workflows/tests.yml/badge.svg)

A Python data-modelling pipeline and FastAPI service for stated-preference cross-border transport analysis in the Greater Bay Area. Includes long-format survey preparation, L1-regularized logistic regression, Value of Travel Time Savings (VTTS) estimation, a deterministic synthetic demo mode, and a 27-case automated `pytest` CI suite.

## Features

- **Data & modelling pipeline (`model.py`):** Reshapes scenario attributes (`datamode/`) and survey records into long-format choice sets, standardizes features, fits scenario-specific L1 logistic regression models (`saga`, `C=5`, `max_iter=5000`), and computes VTTS from time/fare coefficient ratios.
- **REST API (`api.py`):** FastAPI service with Pydantic input validation, lazy data loading, in-memory scenario model caching, and interactive Swagger docs at `/docs`.
- **Synthetic demo mode:** Runs end-to-end without private survey files (`GBA_DEMO_MODE=1`) and tags responses with `data_source: "synthetic_demo"`.
- **Automated testing & CI (`tests/test_demo_api.py`):** 27 `pytest` + `TestClient` cases covering endpoints, boundary/negative validation, caching, directional model behavior, and `503` error handling, executed automatically via GitHub Actions.

## Quickstart (Demo Mode)

Python 3.10+ recommended.

```bash
git clone https://github.com/Anon-tokyo123/Greater-Bay-Area-Travel-Choice-Recommender.git
cd Greater-Bay-Area-Travel-Choice-Recommender
python -m venv .venv
```

Activate the environment, install dependencies, and start the server in demo mode:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:GBA_DEMO_MODE = "1"
uvicorn api:app --reload
```

```bash
# macOS / Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
GBA_DEMO_MODE=1 uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service status and active data source (`synthetic_demo` or `restricted_survey`). |
| `GET` | `/vtts?purpose=Work` | Estimated VTTS (HKD/hour) by distance tier (`Work` or `Non-Work`). |
| `POST` | `/predict_choice` | Binary chosen-vs-not-chosen score for one transport mode given trip attributes. |

### Example Request (`POST /predict_choice`)

Query parameters: `purpose=Work`, `distance=Short (50km)`, `mode=HSR`

Supported modes: `Bus/MTR`, `HSR`, `Taxi`, `Private Car`, `eVTOL`.

```json
{
  "fare": 120,
  "in_vehicle_time": 45,
  "waiting_time": 15,
  "access_egress_time": 18,
  "transfer_time": 4,
  "crowding_level": 0.3,
  "customs_clearance_time": 15
}
```

All numeric attributes must be non-negative and `crowding_level` must be within `[0, 1]`; invalid payloads or query enums return HTTP `422`.

## Automated Tests (`pytest`)

The test suite runs against deterministic synthetic demo data and requires no private files:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

### Test Coverage (`tests/test_demo_api.py` — 27 Cases)

- **Health & demo metadata:** Verifies `GET /` reports `synthetic_demo` and the demo notice.
- **VTTS endpoints:** Validates `Work` and `Non-Work` responses across all three distance tiers (`Short (50km)`, `Medium (100km)`, `Long (150km)`) and rejects invalid `purpose` values (`422`).
- **Transport mode coverage:** Tests `POST /predict_choice` across all 5 supported modes (`Bus/MTR`, `HSR`, `Taxi`, `Private Car`, `eVTOL`).
- **Boundary value analysis:** Confirms `crowding_level` accepts `0.0` and `1.0` (`200`) and rejects `-0.01` and `1.01` (`422`).
- **Negative & schema validation:** Parametrized checks rejecting negative values on all 6 numeric trip fields, invalid query enums (`purpose`, `distance`, `mode`), and missing required JSON fields (`422`).
- **Caching & determinism:** Confirms repeated requests populate/reuse `models_cache` and produce identical scores.
- **Directional sanity check:** Confirms a substantially higher fare lowers the predicted choice probability.
- **Missing-workbook resilience:** Verifies that with demo mode disabled and no local workbook present, `GET /` stays healthy (`200`) while `/vtts` and `/predict_choice` return HTTP `503`.

GitHub Actions (`.github/workflows/tests.yml`) runs this suite on Python 3.11 for pushes to `main` / `recommender-*` and pull requests targeting `main`.

## Running with the Restricted Survey Workbook

The original 1,000-respondent survey workbook is confidential and excluded from this repository. To run against an approved local workbook containing the expected `Full` sheet, unset `GBA_DEMO_MODE` and set `GBA_SURVEY_PATH`:

```powershell
# Windows PowerShell
Remove-Item Env:GBA_DEMO_MODE -ErrorAction SilentlyContinue
$env:GBA_SURVEY_PATH = "C:\path\to\approved-survey.xlsx"
uvicorn api:app --reload
```

```bash
# macOS / Linux
unset GBA_DEMO_MODE
export GBA_SURVEY_PATH="/path/to/approved-survey.xlsx"
uvicorn api:app --reload
```

If the workbook is unavailable, the server starts normally and returns HTTP `503` on data-dependent endpoints.

## Scope & Limitations

- **Data confidentiality:** Underlying survey records, fitted coefficients, and empirical performance metrics cannot be published. Demo outputs (`GBA_DEMO_MODE=1`) are strictly synthetic and only exercise the pipeline and API.
- **Model formulation:** Each scenario model fits on all available records without train/test holdout evaluation. `POST /predict_choice` returns an unnormalized binary score for one requested mode rather than a joint softmax/multinomial probability distribution across all modes.
- **Planned improvements:** Add a multinomial choice specification (normalized joint mode probabilities) and respondent-level cross-validation while keeping restricted survey outputs private.

## License

See [LICENSE](LICENSE).
