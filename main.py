# ============================================================
# PURPOSE: SHOPVERSE CHURN API -- load model/, serve predictions.
# ============================================================
import json, os, time, uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from typing import Optional
from fastapi import Depends, FastAPI, Header, HTTPException, Request    # add Depends, Header
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from schemas import CustomerFeatures, BatchRequest, PredictionResponse, BatchResponse

MODEL_DIR = os.getenv("MODEL_DIR", "model")
LOG_FILE = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))
NUMERIC = ["tenure_months", "orders_90d", "avg_order_value", "days_since_last_order",
           "support_tickets_90d", "discount_usage_pct", "app_sessions_per_week", "returns_90d"]

app = FastAPI(title="ShopVerse Churn API", version="1.0.1")

# ============================================================
# PURPOSE: API KEY -- read the secret from the environment only.
# ============================================================
API_KEY = os.getenv("API_KEY")                     # never write the key itself in code
if not API_KEY:
    print("WARNING: API_KEY is not set -- predict endpoints are open (development only)")


def check_api_key(x_api_key: Optional[str] = Header(default=None)):
    """Reject requests whose X-API-Key header does not match the secret."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

try:                                                    # load once, when the API starts
    model = mlflow.sklearn.load_model(MODEL_DIR)
    model_info = json.loads(Path(MODEL_DIR, "model_info.json").read_text())
except Exception as error:
    model, model_info = None, {}
    print(f"Model could not be loaded from {MODEL_DIR}: {error}")


def to_frame(customers):
    """Turn validated requests into the DataFrame the pipeline was trained on."""
    df = pd.DataFrame([c.model_dump(exclude={"customer_id"}) for c in customers])
    df["city_tier"] = df["city_tier"].astype(str)                        # same as ML6 training
    df[NUMERIC] = df[NUMERIC].astype(float)                              # None -> NaN
    df["payment_method"] = df["payment_method"].where(df["payment_method"].notna(), np.nan)
    return df[list(model.feature_names_in_)]                             # same column order as training


def predict(customers, mode):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    start = time.perf_counter()
    try:
        probabilities = model.predict_proba(to_frame(customers))[:, 1]
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}")
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    results = []
    for customer, probability in zip(customers, probabilities):
        result = {"customer_id": customer.customer_id,
                  "churn_probability": round(float(probability), 4),
                  "churn_prediction": int(probability >= THRESHOLD),
                  "model_version": str(model_info.get("version", "unknown"))}
        log_prediction(customer, result, mode, latency_ms)
        results.append(result)
    return results


# ============================================================
# PURPOSE: PREDICTION LOG -- one JSON line per scored customer.
# ============================================================
def log_prediction(customer, result, mode, latency_ms):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(),
              "request_id": str(uuid.uuid4()),
              "mode": mode,                                  # single or batch
              **customer.model_dump(),                       # every input feature
              **result,                                      # probability, prediction, version
              "latency_ms": latency_ms}
    with LOG_FILE.open("a") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    body = {"status": "ok" if model is not None else "model_not_loaded",
            "model_loaded": model is not None,
            "model_name": model_info.get("name"),
            "model_version": model_info.get("version"),
            "git_sha": os.getenv("GIT_SHA", "dev")}
    return JSONResponse(status_code=200 if model is not None else 503, content=body)


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(check_api_key)])
def predict_one(customer: CustomerFeatures):
    return predict([customer], mode="single")[0]


# ============================================================
# PURPOSE: CLEAN 422 -- one short message per invalid field.
# ============================================================
@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(part) for part in e["loc"][1:]), "message": e["msg"]}
               for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "Invalid input", "details": details})


# ============================================================
# PURPOSE: BATCH -- up to 100 customers in one request.
# ============================================================
@app.post("/predict/batch", response_model=BatchResponse, dependencies=[Depends(check_api_key)])
def predict_many(request: BatchRequest):
    results = predict(request.customers, mode="batch")
    return {"count": len(results), "predictions": results}
