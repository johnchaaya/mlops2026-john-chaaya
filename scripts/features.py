import argparse

import pandas as pd

from rental_pricing.features import FeatureEngineer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--landmarks",
        default="data/landmarks.csv",
    )

    args = parser.parse_args()

    landmarks = pd.read_csv(args.landmarks)

    FeatureEngineer(landmarks).run_file(
        args.input,
        args.output,
    )


if __name__ == "__main__":
    main()