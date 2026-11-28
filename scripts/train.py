import argparse

from rental_pricing.train import Trainer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)

    args = parser.parse_args()

    Trainer().run_file(args.input)


if __name__ == "__main__":
    main()