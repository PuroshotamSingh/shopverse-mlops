# ============================================================
# PURPOSE: MODEL TESTS -- quality gate on the ML6 test split.
# ============================================================
import mlflow
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split

MIN_RECALL = 0.60        # ML6 rule: catch at least 60% of churners
BASELINE_F1 = 0.415      # ML6 logreg_baseline on the test split -- must be beaten


def load_test_split():
    """Recreate exactly the ML6 test set (same split, same seed)."""
    df = pd.read_csv("shopverse_churn.csv")
    df["city_tier"] = df["city_tier"].astype(str)
    X, y = df.drop(columns=["customer_id", "churned"]), df["churned"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    return X_test, y_test


def test_model_meets_quality_gate():
    model = mlflow.sklearn.load_model("model")
    X_test, y_test = load_test_split()
    predictions = model.predict(X_test)
    recall, f1 = recall_score(y_test, predictions), f1_score(y_test, predictions)
    assert recall >= MIN_RECALL, f"recall {recall:.3f} is below {MIN_RECALL}"
    assert f1 > BASELINE_F1, f"F1 {f1:.3f} does not beat the baseline {BASELINE_F1}"


def test_high_risk_scores_higher_than_low_risk(client, headers, samples):
    high = client.post("/predict", json=samples["single_high_risk"], headers=headers).json()
    low = client.post("/predict", json=samples["single_low_risk"], headers=headers).json()
    assert high["churn_probability"] > low["churn_probability"]


def test_missing_values_are_handled(client, headers, samples):
    customer = {**samples["single_high_risk"], "avg_order_value": None, "payment_method": None}
    assert client.post("/predict", json=customer, headers=headers).status_code == 200
