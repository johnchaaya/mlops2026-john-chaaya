import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import mean_absolute_error

from rental_pricing.base import Stage
from rental_pricing.features import FeatureEngineer
from rental_pricing.model_loader import load_prediction_model
from rental_pricing.preprocess import Preprocessor

logger = logging.getLogger(__name__)


def numerical_pvalue(reference, current):
    reference = pd.to_numeric(
        reference, errors="coerce"
    ).dropna()

    current = pd.to_numeric(
        current, errors="coerce"
    ).dropna()

    if reference.empty or current.empty:
        return np.nan

    return float(
        ks_2samp(reference, current).pvalue
    )


def categorical_pvalue(reference, current):
    reference = reference.astype("string").fillna("unknown")
    current = current.astype("string").fillna("unknown")

    if reference.empty or current.empty:
        return np.nan

    counts = pd.concat(
        [
            reference.value_counts(),
            current.value_counts(),
        ],
        axis=1,
    ).fillna(0)

    if len(counts) <= 1:
        return 1.0

    observed = counts.T.to_numpy(dtype=float)

    return float(
        chi2_contingency(observed).pvalue
    )


def drift_detected(report, threshold=0.2):
    tested = report["p_value"].notna()

    if not tested.any():
        raise ValueError("No testable features")

    proportion = report.loc[tested, "drift"].mean()

    return bool(proportion > threshold)


class DriftDetector(Stage):
    def run(self, reference, current):
        results = []

        for col in reference.columns:
            if col in FeatureEngineer.CATEGORICAL:
                test = "chi_square"

                p_value = categorical_pvalue(
                    reference[col], current[col]
                )

            else:
                test = "ks"

                p_value = numerical_pvalue(
                    reference[col], current[col]
                )

            results.append({
                "feature": col,
                "test": test,
                "p_value": p_value,
                "drift": p_value < 0.05,
            })

        return pd.DataFrame(results)

    def run_file(
        self,
        drop1_path,
        drop2_path,
        landmarks_path,
        output_path,
        threshold=0.2,
    ):
        try:
            drop1 = pd.read_csv(drop1_path)
            drop2 = pd.read_csv(drop2_path)
            landmarks = pd.read_csv(landmarks_path)

            engineer = FeatureEngineer(landmarks)

            reference = engineer.run(
                Preprocessor().run(drop1)
            )

            current = engineer.run(
                Preprocessor().run(drop2)
            )

            report = self.run(reference, current)

            Path(output_path).parent.mkdir(
                parents=True, exist_ok=True
            )

            report.to_csv(output_path, index=False)

            tested = report["p_value"].notna()
            count = int(report["drift"].sum())
            total = int(tested.sum())

            detected = drift_detected(
                report, threshold
            )

            print("\n--- DRIFT REPORT ---")
            print(report.to_string(index=False))

            print(f"\nTested features: {total}")
            print(f"Drifted features: {count}")
            print(f"Drift percentage: {count / total:.2%}")

            # Evaluate the current champion
            loaded = load_prediction_model()

            print("\n--- CHAMPION PERFORMANCE ---")
            print(f"Model version: {loaded.model_version}")

            for name, data in [
                ("Drop 1", drop1),
                ("Drop 2", drop2),
            ]:
                price = pd.to_numeric(
                    data["nightly_price"],
                    errors="coerce",
                )

                valid = np.isfinite(price) & (price > 0)
                X = data.loc[valid].drop(
                    columns="nightly_price"
                )

                y = price.loc[valid]

                predictions = loaded.model.predict(X)

                mae = mean_absolute_error(y, predictions)

                print(f"{name} MAE: {mae:.2f}")

            print(f"\nReport saved to: {output_path}")

            if detected:
                print("WARNING: Data drift detected")
                return 1

            print("No significant overall drift detected")
            return 0

        except Exception:
            logger.exception("Drift job failed")
            return 2