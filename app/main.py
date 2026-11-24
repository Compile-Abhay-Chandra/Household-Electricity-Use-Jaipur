import json
import logging
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        if hasattr(record, "extra_data"):
            log_record.update(record.extra_data)
        return json.dumps(log_record)


logger = logging.getLogger("mp163_api")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logger.handlers = [handler]

app = FastAPI(title="MP163 Jaipur Electricity Predictor")

MODEL_PATH = Path("models/model.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class PredictRequest(BaseModel):
    rooms: float
    members: float
    ac_hours_per_day: float
    avg_temp_c: float = Field(..., le=65)
    house_area_sqft: float = Field(..., ge=150)
    solar_kw: float
    connection: Literal["domestic", "domestic_plus", "shop_cum_home"]
    feeder: Literal["Feeder-1", "Feeder-2", "Feeder-3"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    global model
    if model is None and MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)

    df = pd.DataFrame([req.model_dump()])
    pred = float(model.predict(df)[0])

    logger.info(
        "prediction_served",
        extra={
            "extra_data": {
                "feeder": req.feeder,
                "connection": req.connection,
                "prediction_kwh": round(pred, 2),
            }
        },
    )
    return {"prediction": pred}