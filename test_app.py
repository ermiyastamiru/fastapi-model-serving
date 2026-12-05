import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

if not Path("model.joblib").exists():
    subprocess.run([sys.executable, "train.py"], check=True)

from app import app  # noqa: E402


def test_health_and_predict():
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        r = client.post("/predict", json={"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2})
        assert r.status_code == 200
        assert r.json()["label"] == "setosa"


def test_validation_error():
    with TestClient(app) as client:
        r = client.post("/predict", json={"sepal_length": -1})
        assert r.status_code == 422
