"""
Prediction API: the food delivery app sends an order, we return the estimated delivery time.
Run: uvicorn delivery_time.api:app --reload
Docs/test page: http://127.0.0.1:8000/docs
"""
import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from delivery_time.config import load_config
from delivery_time.logger import get_logger

logger = get_logger("api")
CFG = load_config()

# The model lives here after startup (loaded ONCE, reused for every request)
STATE: dict = {}


# ---------- 1. Startup / shutdown ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(CFG["paths"]["model"])
    meta_path = Path(CFG["paths"]["model_metadata"])
    STATE["model"] = joblib.load(model_path)
    STATE["meta"] = json.loads(meta_path.read_text())
    logger.info("Model loaded: %s (trained %s)", STATE["meta"]["model_name"], STATE["meta"]["trained_at"])
    yield                      # <- the server runs while we're "paused" here
    STATE.clear()
    logger.info("API shut down")


app = FastAPI(
    title="Delivery Time Prediction API",
    description="Predicts food delivery time in minutes for a new order.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- 2. What a valid request looks like (Pydantic) ----------
class OrderRequest(BaseModel):
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad"]
    restaurant_lat: float = Field(..., ge=6, le=37, description="Restaurant latitude")
    restaurant_lon: float = Field(..., ge=68, le=98, description="Restaurant longitude")
    customer_lat: float = Field(..., ge=6, le=37)
    customer_lon: float = Field(..., ge=68, le=98)
    rider_age: Optional[float] = Field(None, ge=18, le=65)
    rider_rating: Optional[float] = Field(None, ge=1, le=5)
    weather: Optional[Literal["Sunny", "Cloudy", "Rainy", "Stormy", "Foggy"]] = None
    traffic: Literal["Low", "Medium", "High", "Jam"]
    vehicle_type: Literal["motorcycle", "scooter", "bicycle"]
    items_count: int = Field(..., ge=1, le=50)
    festival: Literal["Yes", "No"] = "No"
    order_time: Optional[datetime] = Field(None, description="Defaults to now if not sent")

    # Example shown on the /docs test page
    model_config = {
        "json_schema_extra": {
            "examples": [{
                "city": "Bengaluru",
                "restaurant_lat": 12.9716, "restaurant_lon": 77.5946,
                "customer_lat": 12.9900, "customer_lon": 77.6100,
                "rider_age": 28, "rider_rating": 4.6,
                "weather": "Rainy", "traffic": "High", "vehicle_type": "scooter",
                "items_count": 3, "festival": "No",
                "order_time": "2026-12-01T20:15:00",
            }]
        }
    }


# ---------- 3. What we send back ----------
class PredictionResponse(BaseModel):
    predicted_minutes: int
    eta_range: str          # friendly range for the app screen, e.g. "31-36 min"
    algorithm: str
    trained_at: str


# ---------- 4. Endpoints ----------
@app.get("/health")
def health():
    """Is the service alive and is the model loaded? (pinged by monitoring systems)"""
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.get("/model-info")
def model_info():
    """Which model is running and how good was it in testing."""
    if "meta" not in STATE:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return STATE["meta"]


@app.post("/predict", response_model=PredictionResponse)
def predict(order: OrderRequest):
    if "model" not in STATE:
        raise HTTPException(status_code=503, detail="Model not loaded")

    data = order.model_dump()
    order_time = data.pop("order_time") or datetime.now()

    # Build ONE row with exactly the same columns the model was trained on
    row = {
        "order_id": "API_REQUEST",
        "order_time": order_time.strftime("%Y-%m-%d %H:%M:%S"),
        **{k: (np.nan if v is None else v) for k, v in data.items()},  # None -> NaN, like training data
    }
    df = pd.DataFrame([row])

    minutes = float(STATE["model"].predict(df)[0])
    mae = STATE["meta"]["metrics"]["mae"]
    low, high = max(5, round(minutes - mae)), round(minutes + mae)

    logger.info("Prediction %.1f min | city=%s traffic=%s weather=%s items=%d",
                minutes, order.city, order.traffic, order.weather, order.items_count)

    return PredictionResponse(
        predicted_minutes=round(minutes),
        eta_range=f"{low}-{high} min",
        algorithm=STATE["meta"]["model_name"],
        trained_at=STATE["meta"]["trained_at"],
    )