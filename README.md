# Delivery Time Prediction: End-to-End ML Project

Predicts food delivery time (in minutes) when an order is placed, served as a REST API.
Built the way ML teams work in companies: validated data, tracked experiments, tested code,
a Docker container, CI, and drift monitoring.

## Results (held-out test set: newest 20% of orders)

| Model | MAE (min) |
|---|---|
| Baseline (always predict average) | XX |
| **HistGradientBoosting (selected)** | **XX** |

- Predictions within 5 minutes of the real time: **XX%**
- Test split is **time-based** (train on older orders, test on newer) to avoid data leakage.

## Pipeline

```
simulated orders DB -> ingest -> validate -> clean -> train (MLflow) -> evaluate
                                                          |
                                           saved model -> FastAPI -> Docker
                                                          |
                                         drift monitoring on new orders
```

| Stage | File | What it does |
|---|---|---|
| Ingest | `ingest.py` | Pulls orders from the database with SQL |
| Validate | `validate.py` | Quality gate: schema, ranges, duplicates, missing values |
| Clean | `clean.py` | Removes duplicates, fixes impossible values |
| Features | `features.py` | Distance, hour, weekend, peak flag; imputing and encoding in one scikit-learn Pipeline |
| Train | `train.py` | Trains 4 models, logs every run in MLflow, saves the best |
| Evaluate | `evaluate.py` | Error by city/weather/traffic, permutation importance, plots |
| Serve | `api.py` | FastAPI: `/predict`, `/health`, `/model-info` with input validation |
| Monitor | `monitor.py` | Data drift detection with PSI |

## Run it

```powershell
git clone https://github.com/YOUR-USERNAME/delivery-time-prediction.git
cd delivery-time-prediction
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .

python scripts/simulate_orders_db.py
python src/delivery_time/ingest.py
python -m delivery_time.clean
python -m delivery_time.train
pytest -v
uvicorn delivery_time.api:app
```
Open http://127.0.0.1:8000/docs and try `POST /predict`.

### With Docker
```powershell
docker build -t delivery-time-api:1.0 .
docker run --rm -p 8000:8000 delivery-time-api:1.0
```

## Engineering practices
- Settings in `configs/config.yaml`, not hardcoded
- Shared logger writing to console and `logs/pipeline.log`
- 22 automated tests (unit, integration and model-behaviour tests)
- GitHub Actions CI rebuilds data, trains, tests and builds the Docker image on every push
- Data drift monitoring using Population Stability Index (PSI)

## Limitations
- Data is simulated. A real project would read from a production database.
- Very long deliveries (75+ min) are slightly under-predicted.

## Tech stack
Python, pandas, scikit-learn, MLflow, FastAPI, Pydantic, pytest, Docker, GitHub Actions