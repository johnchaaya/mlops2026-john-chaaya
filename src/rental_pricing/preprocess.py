from pathlib import Path

import numpy as np
import pandas as pd

from rental_pricing.base import Stage


class Preprocessor(Stage):
    def run(self, data, *, training=False):
        df = data.copy()

        # 1. Standardize categorical columns
        categories = [
            "room", "property", "host_response",
            "host_superhost", "instant_book", "area_code",
        ]

        for col in categories:
            if col in df.columns:
                df[col] = df[col].astype("string").str.strip().str.lower()
                df[col] = df[col].replace("", pd.NA)

        # 2. Correct inconsistent category names
        if "room" in df.columns:
            df["room"] = df["room"].replace(
                "entire home", "entire home/apt"
            )

        if "property" in df.columns:
            df["property"] = df["property"].replace(
                "entire rental", "entire rental unit"
            )

        # 3. Define valid numerical ranges
        limits = {
            "guests": (1, None),
            "bedrooms": (0, None),
            "beds": (0, None),
            "reviews_total": (0, None),
            "reviews_last_year": (0, None),
            "min_nights": (1, 9998),
            "max_nights": (1, None),
            "avail_30": (0, 30),
            "avail_365": (0, 365),
            "host_listings": (0, None),
            "rating": (0, 5),
            "rating_location": (0, 5),
            "rating_value": (0, 5),
            "rating_clean": (0, 5),
            "pos_x": (None, None),
            "pos_y": (None, None),
            "nightly_price": (None, None),
        }

        # 4. Replace invalid numerical values
        for col, (lower, upper) in limits.items():
            if col in df.columns:
                values = pd.to_numeric(df[col], errors="coerce")
                values = values.replace([np.inf, -np.inf], np.nan)

                if lower is not None:
                    values = values.mask(values < lower)

                if upper is not None:
                    values = values.mask(values > upper)

                df[col] = values

        # 5. Check minimum and maximum stays
        if {"min_nights", "max_nights"}.issubset(df.columns):
            df["min_nights"] = df["min_nights"].mask(
                df["min_nights"] > df["max_nights"]
            )

        # 6. Convert dates
        for col in ["host_start", "first_review", "last_review"]:
            if col in df.columns:
                df[col] = pd.to_datetime(
                    df[col],
                    format="%d/%m/%Y",
                    errors="coerce",
                )

        # 7. Remove invalid prices and duplicates during training
        if training:
            df = df.loc[df["nightly_price"] > 0].copy()

            duplicate = (
                df["listing_key"].notna()
                & df["listing_key"].duplicated()
            )

            df = df.loc[~duplicate]

        return df.reset_index(drop=True)

    def run_file(self, input_path, output_path, *, training=False):
        raw = pd.read_csv(input_path)

        clean = self.run(raw, training=training)

        Path(output_path).parent.mkdir(
            parents=True, exist_ok=True
        )

        clean.to_csv(
            output_path,
            index=False,
            date_format="%d/%m/%Y",
        )

        print(f"Input rows: {len(raw)}")
        print(f"Output rows: {len(clean)}")
        print(f"Saved to: {output_path}")