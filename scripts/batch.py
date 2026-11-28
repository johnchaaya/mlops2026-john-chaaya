import argparse

from rental_pricing.batch import BatchScorer
from rental_pricing.model_loader import DEFAULT_MODEL_URI


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--model-uri",
        default=DEFAULT_MODEL_URI,
    )

    args = parser.parse_args()

    BatchScorer().run_file(
        args.input,
        args.output,
        args.model_uri,
    )


if __name__ == "__main__":
    main()