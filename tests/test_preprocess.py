import pandas as pd

from rental_pricing.preprocess import Preprocessor


def sample_data():
    return pd.DataFrame({
        "row_id": [1, 2, 3],
        "listing_key": ["a", "b", "a"],
        "room": ["ENTIRE HOME/APT", "Private room ", "entire home"],
        "guests": [4, 0, 4],
        "bedrooms": [2, -1, 2],
        "nightly_price": [100, 80, 100],
    })


def test_clean_categories():
    result = Preprocessor().run(sample_data())

    assert result.loc[0, "room"] == "entire home/apt"
    assert result.loc[1, "room"] == "private room"


def test_invalid_values():
    result = Preprocessor().run(sample_data())

    assert pd.isna(result.loc[1, "guests"])
    assert pd.isna(result.loc[1, "bedrooms"])


def test_training_duplicates():
    result = Preprocessor().run(sample_data(), training=True)

    assert len(result) == 2


def test_prediction_preserves_rows():
    data = sample_data().drop(columns="nightly_price")
    result = Preprocessor().run(data)

    assert len(result) == 3
    assert result["row_id"].tolist() == [1, 2, 3]