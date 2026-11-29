import os

import mlflow
import pandas as pd
from mlflow import MlflowClient

from rental_pricing.base import Stage
from rental_pricing.features import FeatureEngineer
from rental_pricing.preprocess import Preprocessor
from rental_pricing.promotion import Drop2Preparer, Promoter
from rental_pricing.tracking import MODEL_NAME, TrackedTrainer


class ContinuousPromotion(Stage):
    def run(self):
        mlflow.set_tracking_uri(
            os.getenv(
                "MLFLOW_TRACKING_URI",
                "sqlite:///mlflow.db",
            )
        )

        # Verify that a champion exists
        MlflowClient().get_model_version_by_alias(
            MODEL_NAME, "champion"
        )

        print("\n--- STEP 1: PREPROCESSING ---")

        Preprocessor().run_file(
            "data/drop-2/listings.csv",
            "data/processed/drop2.csv",
            training=True,
        )

        print("\n--- STEP 2: FEATURE ENGINEERING ---")

        landmarks = pd.read_csv("data/landmarks.csv")

        FeatureEngineer(landmarks).run_file(
            "data/processed/drop2.csv",
            "data/features/drop2.csv",
        )

        print("\n--- STEP 3: PREPARE HOLDOUT ---")

        Drop2Preparer().run_file(
            "data/drop-1/listings.csv",
            "data/features/drop2.csv",
            "data/drop-2/listings.csv",
            "data/promotion",
        )

        print("\n--- STEP 4: TRAIN CHALLENGER ---")

        TrackedTrainer().run_file(
            "data/promotion/development.csv",
            "data/landmarks.csv",
            dataset="drop2",
        )

        print("\n--- STEP 5: MODEL PROMOTION ---")

        Promoter().run_file(
            "data/promotion/holdout.csv"
        )

        print("\nContinuous promotion completed.")