from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from rental_pricing.base import Stage
from rental_pricing.model_loader import (
    DEFAULT_MODEL_URI,
    load_prediction_model,
)
from rental_pricing.prediction_log import PredictionLogger


class BatchScorer(Stage):
    def run(self, data, model_uri=DEFAULT_MODEL_URI):
        # Check that row identifiers exist
        if "row_id" not in data.columns:
            raise ValueError("Missing row_id column")

        # Load the model
        loaded = load_prediction_model(model_uri)

        # Remove the target if it exists
        inputs = data.drop(
            columns="nightly_price",
            errors="ignore",
        )

        # Generate predictions
        if len(inputs) == 0:
            predictions = np.array([])
        else:
            predictions = np.asarray(
                loaded.model.predict(inputs),
                dtype=float,
            )

        # Verify predictions
        if predictions.shape != (len(data),):
            raise ValueError("Prediction count mismatch")

        if not np.isfinite(predictions).all():
            raise ValueError("Invalid predictions detected")

        # Create the required output format
        output = pd.DataFrame({
            "row_id": data["row_id"].to_numpy(),
            "prediction": predictions,
        })

        return output, inputs, loaded

    def run_file(
        self,
        input_path,
        output_path,
        model_uri=DEFAULT_MODEL_URI,
        *,
        log_dir="logs",
    ):
        start = perf_counter()

        # Read raw data
        data = pd.read_csv(input_path)

        # Run batch scoring
        output, inputs, loaded = self.run(
            data, model_uri
        )

        # Save predictions
        Path(output_path).parent.mkdir(
            parents=True, exist_ok=True
        )

        output.to_csv(output_path, index=False)

        # Calculate average processing latency
        elapsed_ms = (perf_counter() - start) * 1000

        latency_ms = elapsed_ms / max(len(data), 1)

        # Log every prediction
        logger = PredictionLogger(log_dir)

        logger.log(
            inputs,
            output["prediction"],
            loaded,
            latency_ms,
        )

        print("\n--- BATCH SCORING RESULTS ---")
        print(f"Input rows: {len(data)}")
        print(f"Predictions: {len(output)}")
        print(f"Model name: {loaded.model_name}")
        print(f"Model version: {loaded.model_version}")
        print(f"Model alias: {loaded.model_alias}")
        print(f"Latency per row: {latency_ms:.4f} ms")
        print(f"Predictions saved to: {output_path}")
        print(f"Logs saved to: {logger.path}")

        return output