import argparse

from rental_pricing.preprocess import Preprocessor


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--training", action="store_true")

    args = parser.parse_args()

    Preprocessor().run_file(
        args.input,
        args.output,
        training=args.training,
    )


if __name__ == "__main__":
    main()