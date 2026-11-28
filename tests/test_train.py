import numpy as np
import pandas as pd

from rental_pricing.train import Trainer, prepare_inputs


def sample_data():
    return pd.DataFrame({
        "row_id": range(1, 11),
        "listing_key": [str(i) for i in range(10)],
        "guests": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
        "room": ["private room"] * 5
        + ["entire home/apt"] * 5,
        "nightly_price": [
            50, 70, 90, 110, 130,
            80, 100, 120, 140, 160,
        ],
    })


def test_prepare_inputs():
    result = prepare_inputs(sample_data())

    assert "row_id" not in result.columns
    assert "listing_key" not in result.columns
    assert "nightly_price" not in result.columns
    assert "guests" in result.columns
    assert "room" in result.columns


def test_split():
    train, validation = Trainer().split(sample_data())

    assert len(train) == 8
    assert len(validation) == 2

    assert set(train["listing_key"]).isdisjoint(
        validation["listing_key"]
    )


def test_train_linear_regression():
    trainer = Trainer()

    train, validation = trainer.split(sample_data())

    model, metrics = trainer.run(
        train,
        validation,
        "linear_regression",
    )

    assert model is not None
    assert metrics["mae"] >= 0
    assert np.isfinite(metrics["mae"])
    assert np.isfinite(metrics["rmse"])