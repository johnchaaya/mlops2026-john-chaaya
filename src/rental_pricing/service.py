from contextlib import asynccontextmanager
from time import perf_counter

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI

from rental_pricing.base import Stage
from rental_pricing.model_loader import (
    DEFAULT_MODEL_URI,
    load_prediction_model,
)
from rental_pricing.prediction_log import PredictionLogger


class OnlineService(Stage):
    def __init__(
        self,
        model_uri=DEFAULT_MODEL_URI,
        log_dir="logs",
    ):
        # Load the model once
        self.loaded = load_prediction_model(model_uri)

        # Create one prediction log per service start
        self.logger = PredictionLogger(log_dir)

    def run(self, listing):
        start = perf_counter()

        # Convert JSON into a DataFrame
        inputs = pd.DataFrame([listing])

        inputs = inputs.drop(
            columns="nightly_price",
            errors="ignore",
        )

        # Generate prediction
        predictions = np.asarray(
            self.loaded.model.predict(inputs),
            dtype=float,
        )

        if predictions.shape != (1,):
            raise ValueError("Prediction count mismatch")

        if not np.isfinite(predictions).all():
            raise ValueError("Invalid prediction")

        # Calculate latency
        latency_ms = (perf_counter() - start) * 1000

        # Log the prediction
        self.logger.log(
            inputs,
            predictions,
            self.loaded,
            latency_ms,
        )

        # Return the response
        return {
            "prediction": float(predictions[0]),
        }

    @classmethod
    def create_app(
        cls,
        model_uri=DEFAULT_MODEL_URI,
        log_dir="logs",
    ):
        @asynccontextmanager
        async def lifespan(app):
            app.state.service = cls(model_uri, log_dir)
            yield

        app = FastAPI(
            title="Rental Price Prediction API",
            version="1.0.0",
            lifespan=lifespan,
        )

        @app.get("/health")
        def health():
            loaded = app.state.service.loaded

            return {
                "status": "healthy",
                "model_name": loaded.model_name,
                "model_version": loaded.model_version,
                "model_alias": loaded.model_alias,
            }

        @app.post("/predict")
        def predict(
            listing: dict[str, str | int | float | bool | None],
        ):
            return app.state.service.run(listing)

        return app

    @classmethod
    def serve(cls, model_uri, host, port):
        app = cls.create_app(model_uri)

        uvicorn.run(app, host=host, port=port)