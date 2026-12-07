
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab10" / "src"))

from api import app


@pytest.fixture(scope="module")
def client():
    # Context manager запускает startup и загружает модель
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_predict_valid_image(client):
    image = [[0.0 for _ in range(28)] for _ in range(28)]

    response = client.post("/predict", json={"image": image})

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["predicted_class"] <= 9
    assert len(data["probabilities"]) == 10
    assert abs(sum(data["probabilities"]) - 1.0) < 1e-5


def test_predict_invalid_shape(client):
    image = [[0.0 for _ in range(27)] for _ in range(28)]

    response = client.post("/predict", json={"image": image})

    assert response.status_code == 400
