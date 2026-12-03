# ============================================================
# PURPOSE: SCHEMAS -- what a valid request and response look like.
# ============================================================
from typing import Literal, Optional
from pydantic import BaseModel, Field

EXAMPLE = {"customer_id": "C90001", "city_tier": 2, "membership": "Free", "payment_method": "COD",
           "tenure_months": 4, "orders_90d": 1, "avg_order_value": 650.0, "days_since_last_order": 58,
           "support_tickets_90d": 3, "discount_usage_pct": 62.0, "app_sessions_per_week": 0.8, "returns_90d": 0}


class CustomerFeatures(BaseModel):
    customer_id: str = Field(min_length=1)
    city_tier: Literal[1, 2, 3]
    membership: Literal["Free", "Plus"]
    payment_method: Optional[Literal["UPI", "Card", "COD", "Wallet"]] = None   # may be missing
    tenure_months: int = Field(ge=1, le=120)
    orders_90d: int = Field(ge=0, le=200)
    avg_order_value: Optional[float] = Field(default=None, ge=0)              # may be missing
    days_since_last_order: int = Field(ge=0, le=365)
    support_tickets_90d: int = Field(ge=0, le=50)
    discount_usage_pct: float = Field(ge=0, le=100)
    app_sessions_per_week: Optional[float] = Field(default=None, ge=0)        # may be missing
    returns_90d: int = Field(ge=0, le=50)

    model_config = {"json_schema_extra": {"examples": [EXAMPLE]}}             # pre-fills /docs


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: int
    model_version: str

    model_config = {"protected_namespaces": ()}     # allows a field name that starts with "model_"


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]
