import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from rental_pricing.base import Stage
from rental_pricing.tracking import (
    EXPERIMENT_NAME,
    MODEL_NAME,
    get_git_commit,
)


class Drop2Preparer(Stage):
    def run(self, drop1, drop2_features, drop2_raw):
        # Identify listings that did not appear in Drop 1
        old_keys = set(drop1["listing_key"].dropna())
        current_keys = set(
            drop2_features["listing_key"].dropna()
        )

        new_keys = sorted(current_keys - old_keys)

        # Reserve half of the new listings
        _, holdout_keys = train_test_split(
            new_keys,
            test_size=0.5,
            random_state=42,
        )

        mask = drop2_features["listing_key"].isin(
            holdout_keys
        )

        development = drop2_features.loc[~mask].copy()
        holdout_features = drop2_features.loc[mask]

        # Retrieve original dirty rows for evaluation
        holdout = drop2_raw.loc[
            drop2_raw["row_id"].isin(
                holdout_features["row_id"]
            )
        ].copy()

        # Verify that there is no listing overlap
        if len(holdout) != len(holdout_features):
            raise ValueError("Holdout row mismatch")

        if not set(holdout["listing_key"]).isdisjoint(
            development["listing_key"]
        ):
            raise ValueError("Data leakage detected")

        if not set(holdout["listing_key"]).isdisjoint(
            old_keys
        ):
            raise ValueError("Holdout contains old listings")

        return development, holdout

    def run_file(
        self,
        drop1_path,
        drop2_features_path,
        drop2_raw_path,
        output_dir,
    ):
        drop1 = pd.read_csv(drop1_path)
        features = pd.read_csv(drop2_features_path)
        raw = pd.read_csv(drop2_raw_path)

        development, holdout = self.run(
            drop1, features, raw
        )

        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        development.to_csv(
            output / "development.csv",
            index=False,
        )

        holdout.to_csv(
            output / "holdout.csv",
            index=False,
        )

        print(f"Development rows: {len(development)}")
        print(f"Holdout rows: {len(holdout)}")
        print("Data leakage check: PASSED")
        print(f"Files saved to: {output}")


def should_promote(champion_mae, challenger_mae):
    return challenger_mae < champion_mae


class Promoter(Stage):
    def run(self, holdout):
        client = MlflowClient()

        # Retrieve the two registered versions
        champion = client.get_model_version_by_alias(
            MODEL_NAME, "champion"
        )

        challenger = client.get_model_version_by_alias(
            MODEL_NAME, "challenger"
        )

        # Load the exact model versions
        champion_model = mlflow.pyfunc.load_model(
            f"models:/{MODEL_NAME}/{champion.version}"
        )

        challenger_model = mlflow.pyfunc.load_model(
            f"models:/{MODEL_NAME}/{challenger.version}"
        )

        # Separate raw inputs and actual prices
        X = holdout.drop(columns="nightly_price")
        y = holdout["nightly_price"]

        # Evaluate both models on the same data
        champion_predictions = champion_model.predict(X)
        challenger_predictions = challenger_model.predict(X)

        champion_mae = mean_absolute_error(
            y, champion_predictions
        )

        challenger_mae = mean_absolute_error(
            y, challenger_predictions
        )

        promoted = should_promote(
            champion_mae,
            challenger_mae,
        )

        # Record the promotion evaluation in MLflow
        mlflow.set_experiment(EXPERIMENT_NAME)

        with mlflow.start_run(run_name="promotion_gate"):
            mlflow.log_params({
                "champion_version": champion.version,
                "challenger_version": challenger.version,
                "holdout_rows": len(holdout),
                "git_commit": get_git_commit(),
                "promoted": promoted,
            })

            mlflow.log_metrics({
                "champion_mae": champion_mae,
                "challenger_mae": challenger_mae,
                "mae_improvement": (
                    champion_mae - challenger_mae
                ),
            })

        print("\n--- PROMOTION RESULTS ---")
        print(f"Holdout rows: {len(holdout)}")

        print(
            f"Champion v{champion.version} MAE: "
            f"{champion_mae:.2f}"
        )

        print(
            f"Challenger v{challenger.version} MAE: "
            f"{challenger_mae:.2f}"
        )

        # Promote only when MAE improves
        if promoted:
            client.set_registered_model_alias(
                MODEL_NAME,
                "champion",
                challenger.version,
            )

            print("\nChallenger promoted!")
            print(
                f"New champion: v{challenger.version}"
            )

        else:
            print("\nChallenger rejected.")
            print(
                f"Champion v{champion.version} retained."
            )

        return promoted

    def run_file(self, holdout_path):
        mlflow.set_tracking_uri(
            os.getenv(
                "MLFLOW_TRACKING_URI",
                "sqlite:///mlflow.db",
            )
        )

        holdout = pd.read_csv(holdout_path)

        return self.run(holdout)