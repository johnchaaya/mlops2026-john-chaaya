import argparse

from rental_pricing.tracking import TrackedTrainer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)

    parser.add_argument(
        "--landmarks",
        default="data/landmarks.csv",
    )

    args = parser.parse_args()

    TrackedTrainer().run_file(
        args.input,
        args.landmarks,
    )


if __name__ == "__main__":
    main()