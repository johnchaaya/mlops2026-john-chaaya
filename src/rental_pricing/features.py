from pathlib import Path

import numpy as np
import pandas as pd

from rental_pricing.base import Stage


class FeatureEngineer(Stage):
    NUMERIC = (
        "pos_x", "pos_y", "guests", "rating", "bedrooms", "beds",
        "reviews_total", "reviews_last_year", "min_nights",
        "max_nights", "avail_30", "avail_365", "host_listings",
        "rating_location", "rating_value", "rating_clean",
    )

    CATEGORICAL = (
        "room", "property", "area_code", "host_superhost",
        "host_response", "instant_book",
    )

    AMENITIES = (
        "wifi", "kitchen", "tv", "heating",
        "washer", "dedicated workspace",
    )

    def __init__(self, landmarks):
        self.landmarks = landmarks.copy()

    def run(self, data):
        df = data.reset_index(drop=True)

        # 1. Keep useful existing features
        features = df.reindex(
            columns=self.NUMERIC + self.CATEGORICAL
        ).copy()

        for col in self.NUMERIC:
            features[col] = pd.to_numeric(
                features[col], errors="coerce"
            )

        for col in self.CATEGORICAL:
            features[col] = (
                features[col].astype("string").fillna("unknown")
            )

        # 2. Calculate distances to landmarks
        for landmark in self.landmarks.itertuples(index=False):
            dx = features["pos_x"] - landmark.pos_x
            dy = features["pos_y"] - landmark.pos_y

            features[f"distance_{landmark.name}_km"] = (
                np.hypot(dx, dy) / 1000
            )

        # 3. Extract bathroom information
        bath = df.reindex(columns=["bath_desc"])["bath_desc"]
        bath = bath.astype("string").str.lower().str.strip()

        count = pd.to_numeric(
            bath.str.extract(r"(\d+(?:\.\d+)?)", expand=False),
            errors="coerce",
        )

        features["bathrooms"] = count.mask(
            bath.str.contains("half-bath", na=False)
            & count.isna(),
            0.5,
        )

        features["shared_bathroom"] = (
            bath.str.contains("shared").astype(float)
        )

        # 4. Extract amenities
        amenities = df.reindex(columns=["amenities"])["amenities"]

        amenity_sets = amenities.map(
            lambda value: {
                item.strip().lower()
                for item in str(value).split("|")
                if item.strip()
            }
            if pd.notna(value) else None
        )

        features["amenity_count"] = amenity_sets.map(
            lambda items: len(items)
            if items is not None else np.nan
        )

        for amenity in self.AMENITIES:
            name = "has_" + amenity.replace(" ", "_")

            features[name] = amenity_sets.map(
    lambda items, amenity=amenity: int(amenity in items)
    if items is not None else np.nan
)

        # 5. Extract date information
        dates = df.reindex(
            columns=["host_start", "first_review", "last_review"]
        )

        for col in dates.columns:
            dates[col] = pd.to_datetime(
                dates[col],
                format="%d/%m/%Y",
                errors="coerce",
            )

        features["host_start_year"] = dates["host_start"].dt.year

        days = (
            dates["last_review"] - dates["first_review"]
        ).dt.days

        features["review_history_days"] = days.mask(days < 0)

        return features

    def run_file(self, input_path, output_path):
        raw = pd.read_csv(input_path)

        features = self.run(raw)

        # Preserve identifiers and target separately
        metadata = [
            col for col in ["row_id", "listing_key", "nightly_price"]
            if col in raw.columns
        ]

        output = pd.concat(
            [raw[metadata], features], axis=1
        )

        Path(output_path).parent.mkdir(
            parents=True, exist_ok=True
        )

        output.to_csv(output_path, index=False)

        print(f"Rows: {len(features)}")
        print(f"Model features: {features.shape[1]}")
        print(f"Saved to: {output_path}")