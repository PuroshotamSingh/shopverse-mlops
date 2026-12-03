# ============================================================
# PURPOSE: TEST SET-UP -- settings first, then import the app.
# ============================================================
import json, os, tempfile
from pathlib import Path

import pytest

# main.py reads these when it is imported, so they must be set first
os.environ["API_KEY"] = "test-key"
os.environ["PREDICTION_LOG"] = str(Path(tempfile.gettempdir()) / "shopverse_test_predictions.jsonl")

from fastapi.testclient import TestClient
import main


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def headers():
    return {"X-API-Key": "test-key"}


@pytest.fixture
def samples():
    return json.loads(Path("shopverse_sample_requests.json").read_text())
