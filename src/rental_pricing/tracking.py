import os
import subprocess
from importlib.metadata import version

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

from rental_pricing.model import RentalPriceModel
from rental_pricing.train import Trainer

MODEL_NAME = "rental-pricing"
EXPERIMENT_NAME = "Rental Price Prediction"


def get_git_commit():
    commit = os.getenv("GIT_COMMIT")

    if commit:
        return commit

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class TrackedTrainer(Trainer):
    def run_file(
    self,
    input_path,
    landmarks_path,
    *,
    dataset="drop1",
):
        # 1. Configure MLflow
        mlflow.set_tracking_uri(
            os.getenv(
                "MLFLOW_TRACKING_URI",
                "sqlite:///mlflow.db",
            )
        )

        mlflow.set_experiment(EXPERIMENT_NAME)

        # 2. Load datasets
        data = pd.read_csv(input_path)
        landmarks = pd.read_csv(landmarks_path)

        train, validation = self.split(data)

        baseline = [
            train["nightly_price"].median()
        ] * len(validation)

        baseline_mae = mean_absolute_error(
            validation["nightly_price"],
            baseline,
        )

        print(f"Baseline MAE: {baseline_mae:.2f}")

        results = []

        # 3. Train and track each model
        for name in self.MODELS:
            with mlflow.start_run(run_name=name):
                print(f"\nTraining {name}...", flush=True)

                model, metrics = self.run(
                    train,
                    validation,
                    name,
                )

                # Log training information
                mlflow.log_params({
                    "model_type": name,
                    "dataset": dataset,
                    "training_rows": len(train),
                    "validation_rows": len(validation),
                    "random_state": 42,
                    "optimization_metric": "mae",
                    "git_commit": get_git_commit(),
                })

                # Log model hyperparameters
                estimator = (
                    model.steps[-1][1]
                    if hasattr(model, "steps")
                    else model
                )

                mlflow.log_params({
                    f"model__{key}": value
                    for key, value in
                    estimator.get_params(deep=False).items()
                })

                # Log evaluation metrics
                mlflow.log_metrics({
                    **metrics,
                    "baseline_mae": baseline_mae,
                })

                # Package the complete prediction model
                wrapped_model = RentalPriceModel(
                    model,
                    landmarks,
                )

                requirements = [
                    f"{package}=={version(package)}"
                    for package in (
                        "mlflow",
                        "pandas",
                        "numpy",
                        "scikit-learn",
                        "catboost",
                        "cloudpickle",
                    )
                ]

                # Save model to MLflow
                model_info = mlflow.pyfunc.log_model(
                    name="model",
                    python_model=wrapped_model,
                    code_paths=["src/rental_pricing"],
                    pip_requirements=requirements,
                )

                results.append({
                    "model": name,
                    **metrics,
                    "model_uri": model_info.model_uri,
                })

                print(f"MAE: {metrics['mae']:.2f}")
                print(f"RMSE: {metrics['rmse']:.2f}")
                print(f"R2: {metrics['r2']:.4f}")

        # 4. Select the best model
        comparison = pd.DataFrame(results)
        comparison = comparison.sort_values("mae")

        best = comparison.iloc[0]

        print("\n--- MODEL COMPARISON ---")

        print(
            comparison[
                ["model", "mae", "rmse", "r2"]
            ].round(4).to_string(index=False)
        )

        # 5. Register the best model
        registered = mlflow.register_model(
            model_uri=best["model_uri"],
            name=MODEL_NAME,
        )

        client = MlflowClient()

        client.set_model_version_tag(
            MODEL_NAME,
            registered.version,
            "model_type",
            best["model"],
        )

        client.set_model_version_tag(
            MODEL_NAME,
            registered.version,
            "dataset",
            dataset,
        )

        # 6. Assign the initial champion alias
        aliases = client.get_registered_model(
            MODEL_NAME
        ).aliases

        if dataset == "drop2":
            client.set_registered_model_alias(
                MODEL_NAME,
                "challenger",
                registered.version,
            )

            print("\n--- CHALLENGER REGISTERED ---")
            print(f"Model: {best['model']}")
            print(f"Version: {registered.version}")
            print("Alias: challenger")

        elif "champion" not in aliases:
            client.set_registered_model_alias(
                MODEL_NAME,
                "champion",
                registered.version,
            )

            print("\n--- CHAMPION REGISTERED ---")
            print(f"Model: {best['model']}")
            print(f"Version: {registered.version}")
            print("Alias: champion")
        else:
            print("\nExisting champion preserved.")

        print(f"Best validation MAE: {best['mae']:.2f}")

        return comparison