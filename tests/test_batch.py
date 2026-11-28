import numpy as np
import pandas as pd

from rental_pricing import batch
from rental_pricing.batch import BatchScorer
from rental_pricing.model_loader import LoadedModel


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


def sample_data():
    return pd.DataFrame({
        "row_id": [1, 2, 3],
        "listing_key": ["a", "b", "a"],
        "guests": [4, 0, 4],
        "nightly_price": [100, 80, 100],
    })


def test_batch_preserves_rows(monkeypatch):
    monkeypatch.setattr(
        batch, "load_prediction_model", fake_loader
    )

    output, _, _ = BatchScorer().run(sample_data())

    assert len(output) == 3
    assert output["row_id"].tolist() == [1, 2, 3]


def test_batch_output_columns(monkeypatch):
    monkeypatch.setattr(
        batch, "load_prediction_model", fake_loader
    )

    output, _, _ = BatchScorer().run(sample_data())

    assert output.columns.tolist() == [
        "row_id", "prediction"
    ]


def test_batch_removes_target(monkeypatch):
    monkeypatch.setattr(
        batch, "load_prediction_model", fake_loader
    )

    _, inputs, _ = BatchScorer().run(sample_data())

    assert "nightly_price" not in inputs.columns


def test_batch_logging(monkeypatch, tmp_path):
    monkeypatch.setattr(
        batch, "load_prediction_model", fake_loader
    )

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"
    log_dir = tmp_path / "logs"

    sample_data().to_csv(input_path, index=False)

    BatchScorer().run_file(
        input_path,
        output_path,
        log_dir=log_dir,
    )

    files = list(
        log_dir.glob("*/predictions.csv")
    )

    assert output_path.exists()
    assert len(files) == 1

    logs = pd.read_csv(files[0])

    assert len(logs) == 3
    assert logs["model_version"].tolist() == [2, 2, 2]
    assert logs["model_alias"].tolist() == [
        "champion", "champion", "champion"
    ]