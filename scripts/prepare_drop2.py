import argparse

from rental_pricing.promotion import Drop2Preparer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--drop1",
        default="data/drop-1/listings.csv",
    )

    parser.add_argument(
        "--drop2-features",
        default="data/features/drop2.csv",
    )

    parser.add_argument(
        "--drop2-raw",
        default="data/drop-2/listings.csv",
    )

    parser.add_argument(
        "--output-dir",
        default="data/promotion",
    )

    args = parser.parse_args()

    Drop2Preparer().run_file(
        args.drop1,
        args.drop2_features,
        args.drop2_raw,
        args.output_dir,
    )


if __name__ == "__main__":
    main()