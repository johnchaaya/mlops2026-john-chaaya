import pandas as pd

from rental_pricing.model import RentalPriceModel


class DummyModel:
    def predict(self, X):
        return X["guests"].fillna(2).to_numpy() * 25


def test_raw_prediction():
    landmarks = pd.DataFrame({
        "name": ["centre"],
        "pos_x": [0],
        "pos_y": [0],
    })

    raw = pd.DataFrame({
        "row_id": [1, 2, 3],
        "listing_key": ["a", "b", "a"],
        "guests": [4, 0, 4],
        "room": [
            "ENTIRE HOME/APT",
            "Private room ",
            "entire home",
        ],
    })

    model = RentalPriceModel(
        DummyModel(),
        landmarks,
    )

    predictions = model.predict(None, raw)

    assert len(predictions) == 3
    assert predictions.tolist() == [100, 50, 100]