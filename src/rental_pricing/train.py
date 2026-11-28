import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from rental_pricing.base import Stage
from rental_pricing.features import FeatureEngineer


def prepare_inputs(data):
    # Remove identifiers and target
    X = data.drop(
        columns=["row_id", "listing_key", "nightly_price"],
        errors="ignore",
    ).copy()

    # Prepare numerical and categorical values
    for col in X.columns:
        if col in FeatureEngineer.CATEGORICAL:
            X[col] = (
                X[col].astype("string")
                .fillna("unknown")
                .astype(object)
            )
        else:
            X[col] = pd.to_numeric(
                X[col], errors="coerce"
            ).astype(float)

    return X


def predict_prices(model, X):
    # Prevent negative rental price predictions
    return np.maximum(model.predict(X), 0)


class Trainer(Stage):
    MODELS = (
        "linear_regression",
        "random_forest",
        "catboost",
    )

    def split(self, data):
        return train_test_split(
            data,
            test_size=0.2,
            random_state=42,
        )

    def build_model(self, model_name, X):
        categorical = [
            col for col in X.columns
            if col in FeatureEngineer.CATEGORICAL
        ]

        numerical = [
            col for col in X.columns
            if col not in categorical
        ]

        # CatBoost handles categorical and missing values
        if model_name == "catboost":
            return CatBoostRegressor(
                iterations=600,
                depth=6,
                learning_rate=0.05,
                loss_function="MAE",
                random_seed=42,
                cat_features=categorical,
                verbose=False,
                thread_count=4,
                allow_writing_files=False,
            )

        # Numerical preprocessing
        numeric_pipeline = make_pipeline(
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
            StandardScaler(),
        )

        # Categorical preprocessing
        preprocessing = ColumnTransformer([
            ("numeric", numeric_pipeline, numerical),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ])

        if model_name == "linear_regression":
            model = LinearRegression()

        elif model_name == "random_forest":
            model = RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                max_features=0.8,
                random_state=42,
                n_jobs=-1,
            )

        else:
            raise ValueError(f"Unknown model: {model_name}")

        return make_pipeline(preprocessing, model)

    def run(self, train, validation, model_name):
        # Separate inputs and target
        X_train = prepare_inputs(train)
        y_train = train["nightly_price"]

        X_val = prepare_inputs(validation)
        y_val = validation["nightly_price"]

        # Build and train the model
        model = self.build_model(model_name, X_train)
        model.fit(X_train, y_train)

        # Generate predictions
        predictions = predict_prices(model, X_val)

        # Evaluate the model
        metrics = {
            "mae": mean_absolute_error(y_val, predictions),
            "rmse": np.sqrt(
                mean_squared_error(y_val, predictions)
            ),
            "r2": r2_score(y_val, predictions),
        }

        return model, metrics

    def run_file(self, input_path):
        data = pd.read_csv(input_path)

        train, validation = self.split(data)

        print("\n--- DATA SPLIT ---")
        print(f"Training rows: {len(train)}")
        print(f"Validation rows: {len(validation)}")

        # Simple median-price baseline
        baseline = np.full(
            len(validation),
            train["nightly_price"].median(),
        )

        baseline_mae = mean_absolute_error(
            validation["nightly_price"],
            baseline,
        )

        print(f"Baseline MAE: {baseline_mae:.2f}")

        results = []

        # Train all model families
        for name in self.MODELS:
            print(f"\nTraining {name}...", flush=True)

            _, metrics = self.run(
                train, validation, name
            )

            results.append({
                "model": name,
                **metrics,
            })

            print(f"MAE: {metrics['mae']:.2f}")
            print(f"RMSE: {metrics['rmse']:.2f}")
            print(f"R2: {metrics['r2']:.4f}")

        # Compare models
        comparison = pd.DataFrame(results)
        comparison = comparison.sort_values("mae")

        print("\n--- MODEL COMPARISON ---")
        print(comparison.round(4).to_string(index=False))

        print(
            "\nBest model:",
            comparison.iloc[0]["model"],
        )

        return comparison