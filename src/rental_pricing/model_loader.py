import os
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient

from rental_pricing.tracking import MODEL_NAME

DEFAULT_MODEL_URI = f"models:/{MODEL_NAME}@champion"


@dataclass
class LoadedModel:
    model: object
    model_name: str
    model_version: str | None
    model_alias: str | None


def load_prediction_model(model_uri=DEFAULT_MODEL_URI):
    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "sqlite:///mlflow.db",
        )
    )

    name = MODEL_NAME
    version = None
    alias = None
    load_uri = model_uri

    # Load a registered model
    if model_uri.startswith("models:/"):
        reference = model_uri.removeprefix("models:/")

        if "@" in reference:
            name, alias = reference.split("@", 1)

            client = MlflowClient()

            registered = client.get_model_version_by_alias(
                name, alias
            )

            version = str(registered.version)

            # Load the exact version behind the alias
            load_uri = f"models:/{name}/{version}"

        else:
            name, version = reference.rsplit("/", 1)

    # Load the model
    model = mlflow.pyfunc.load_model(load_uri)

    return LoadedModel(
        model=model,
        model_name=name,
        model_version=version,
        model_alias=alias,
    )