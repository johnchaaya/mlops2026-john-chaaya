import mlflow.pyfunc

from rental_pricing.features import FeatureEngineer
from rental_pricing.preprocess import Preprocessor
from rental_pricing.train import predict_prices, prepare_inputs


class RentalPriceModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model, landmarks):
        self.model = model
        self.landmarks = landmarks.copy()

    def predict(self, context, model_input, params=None):
        # Clean the raw input
        clean = Preprocessor().run(
            model_input,
            training=False,
        )

        # Build the model features
        features = FeatureEngineer(
            self.landmarks
        ).run(clean)

        # Prepare inputs
        X = prepare_inputs(features)

        # Predict rental prices
        return predict_prices(self.model, X)