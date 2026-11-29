import argparse

from rental_pricing.drift import DriftDetector


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--drop1",
        default="data/drop-1/listings.csv",
    )

    parser.add_argument(
        "--drop2",
        default="data/drop-2/listings.csv",
    )

    parser.add_argument(
        "--landmarks",
        default="data/landmarks.csv",
    )

    parser.add_argument(
        "--output",
        default="data/drift_report.csv",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.2,
    )

    args = parser.parse_args()

    return DriftDetector().run_file(
        args.drop1,
        args.drop2,
        args.landmarks,
        args.output,
        args.threshold,
    )


if __name__ == "__main__":
    raise SystemExit(main())