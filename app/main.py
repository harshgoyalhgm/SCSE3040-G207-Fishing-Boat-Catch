import json, logging
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({"level": record.levelname, "message": record.getMessage()})

logger = logging.getLogger("mp273")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trip_hours: float
    distance_from_shore_km: float = Field(le=100)
    crew: int
    wave_height_m: float = Field(ge=0)
    water_temp_c: float
    net_length_m: float
    boat: str
    harbour: str

app = FastAPI(title="MP273 Fishing Boat Catch API")
MODEL_PATH = Path("models/model.joblib")

def get_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run python -m fishing_catch.train first.")
    return joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(request: PredictionRequest):
    model = get_model()
    row = pd.DataFrame([request.model_dump()])
    value = float(model.predict(row)[0])
    logger.info(json.dumps({"event": "prediction", "prediction": round(value, 3)}))
    return {"prediction": value}
