# ============================================================
# PURPOSE: API TESTS -- status codes, response shape, validation, key.
# ============================================================
def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_returns_valid_probability(client, headers, samples):
    response = client.post("/predict", json=samples["single_high_risk"], headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)
    assert body["customer_id"] == "C90001"


def test_predict_rejects_invalid_input(client, headers, samples):
    response = client.post("/predict", json=samples["invalid"], headers=headers)
    assert response.status_code == 422
    fields = {d["field"] for d in response.json()["details"]}
    assert {"membership", "tenure_months", "days_since_last_order"} <= fields


def test_predict_requires_api_key(client, samples):
    assert client.post("/predict", json=samples["single_high_risk"]).status_code == 401
    wrong = {"X-API-Key": "wrong"}
    assert client.post("/predict", json=samples["single_high_risk"], headers=wrong).status_code == 401


def test_batch_counts_all_customers(client, headers, samples):
    response = client.post("/predict/batch", json=samples["batch"], headers=headers)
    assert response.status_code == 200
    assert response.json()["count"] == len(samples["batch"]["customers"])


def test_batch_rejects_more_than_100(client, headers, samples):
    body = {"customers": [samples["single_high_risk"]] * 101}
    assert client.post("/predict/batch", json=body, headers=headers).status_code == 422
