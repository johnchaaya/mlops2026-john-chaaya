import argparse

from rental_pricing.promotion import Promoter


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--holdout",
        default="data/promotion/holdout.csv",
    )

    args = parser.parse_args()

    Promoter().run_file(args.holdout)


if __name__ == "__main__":
    main()