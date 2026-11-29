import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rental_pricing import service
from rental_pricing.model_loader import LoadedModel
from rental_pricing.service import OnlineService


class DummyModel:
    def predict(self, data):
        return np.full(len(data), 100.0)


def fake_loader(model_uri):
    return LoadedModel(
        model=DummyModel(),
        model_name="rental-pricing",
        model_version="2",
        model_alias="champion",
    )


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(
        service,
        "load_prediction_model",
        fake_loader,
    )

    app = OnlineService.create_app(
        log_dir=tmp_path,
    )

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_version"] == "2"


def test_prediction(client):
    response = client.post(
        "/predict",
        json={"guests": 4, "bedrooms": 2},
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == 100.0


def test_incomplete_listing(client):
    response = client.post(
        "/predict",
        json={"guests": None},
    )

    assert response.status_code == 200


def test_invalid_request(client):
    response = client.post(
        "/predict",
        json=[1, 2, 3],
    )

    assert response.status_code == 422


def test_prediction_logging(client, tmp_path):
    client.post("/predict", json={"guests": 2})
    client.post("/predict", json={"guests": 4})

    files = list(
        tmp_path.glob("*/predictions.csv")
    )

    assert len(files) == 1

    logs = pd.read_csv(files[0])

    assert len(logs) == 2
    assert logs["prediction"].tolist() == [100, 100]
    assert logs["model_alias"].tolist() == [
        "champion", "champion"
    ]