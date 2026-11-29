import json

import pandas as pd

from rental_pricing.model_loader import LoadedModel
from rental_pricing.prediction_log import PredictionLogger


def sample_model():
    return LoadedModel(
        model=None,
        model_name="rental-pricing",
        model_version="2",
        model_alias="champion",
    )


def test_log_columns_and_values(tmp_path):
    logger = PredictionLogger(tmp_path)

    inputs = pd.DataFrame({
        "guests": [4],
        "bedrooms": [2],
    })

    logger.log(
        inputs,
        [125.0],
        sample_model(),
        2.5,
    )

    logs = pd.read_csv(logger.path)

    assert logs.columns.tolist() == [
        "logged_at",
        "inputs",
        "prediction",
        "model_name",
        "model_version",
        "model_alias",
        "latency_ms",
    ]

    assert len(logs) == 1
    assert logs.loc[0, "prediction"] == 125.0
    assert logs.loc[0, "model_name"] == "rental-pricing"
    assert logs.loc[0, "model_version"] == 2
    assert logs.loc[0, "model_alias"] == "champion"
    assert logs.loc[0, "latency_ms"] == 2.5

    record = json.loads(logs.loc[0, "inputs"])

    assert record["guests"] == 4
    assert record["bedrooms"] == 2


def test_append_predictions(tmp_path):
    logger = PredictionLogger(tmp_path)

    inputs = pd.DataFrame({"guests": [2]})

    logger.log(inputs, [80.0], sample_model(), 1.0)
    logger.log(inputs, [90.0], sample_model(), 1.5)

    logs = pd.read_csv(logger.path)

    assert len(logs) == 2
    assert logs["prediction"].tolist() == [80.0, 90.0]


def test_separate_runs_and_local_model(tmp_path):
    first = PredictionLogger(tmp_path)
    second = PredictionLogger(tmp_path)

    assert first.path != second.path

    local_model = LoadedModel(
        model=None,
        model_name="rental-pricing",
        model_version=None,
        model_alias=None,
    )

    inputs = pd.DataFrame({"guests": [4]})

    second.log(inputs, [120.0], local_model, 2.0)

    logs = pd.read_csv(second.path)

    assert logs.loc[0, "model_name"] == "rental-pricing"
    assert pd.isna(logs.loc[0, "model_version"])
    assert pd.isna(logs.loc[0, "model_alias"])
    assert pd.read_csv(first.path).empty