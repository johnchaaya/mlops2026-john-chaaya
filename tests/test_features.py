import pandas as pd

from rental_pricing.features import FeatureEngineer


def sample_landmarks():
    return pd.DataFrame({
        "name": ["centre"],
        "pos_x": [0],
        "pos_y": [0],
    })


def sample_listing():
    return pd.DataFrame({
        "row_id": [1],
        "listing_key": ["abc"],
        "pos_x": [3000],
        "pos_y": [4000],
        "amenities": ["Wifi|Kitchen|TV"],
        "bath_desc": ["1.5 shared baths"],
        "host_start": ["01/01/2020"],
        "first_review": ["01/01/2023"],
        "last_review": ["11/01/2023"],
        "nightly_price": [100],
    })


def test_distance():
    result = FeatureEngineer(sample_landmarks()).run(
        sample_listing()
    )

    assert result.loc[0, "distance_centre_km"] == 5


def test_amenities():
    result = FeatureEngineer(sample_landmarks()).run(
        sample_listing()
    )

    assert result.loc[0, "amenity_count"] == 3
    assert result.loc[0, "has_wifi"] == 1
    assert result.loc[0, "has_heating"] == 0


def test_bathrooms():
    result = FeatureEngineer(sample_landmarks()).run(
        sample_listing()
    )

    assert result.loc[0, "bathrooms"] == 1.5
    assert result.loc[0, "shared_bathroom"] == 1


def test_dates():
    result = FeatureEngineer(sample_landmarks()).run(
        sample_listing()
    )

    assert result.loc[0, "host_start_year"] == 2020
    assert result.loc[0, "review_history_days"] == 10


def test_no_target_leakage():
    result = FeatureEngineer(sample_landmarks()).run(
        sample_listing()
    )

    assert "nightly_price" not in result.columns
    assert "listing_key" not in result.columns
    assert "row_id" not in result.columns


def test_prediction_preserves_rows():
    data = pd.DataFrame({
        "row_id": [1, 2, 3],
    })

    result = FeatureEngineer(sample_landmarks()).run(data)

    assert len(result) == 3