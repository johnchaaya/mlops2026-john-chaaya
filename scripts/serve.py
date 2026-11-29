import argparse

from rental_pricing.model_loader import DEFAULT_MODEL_URI
from rental_pricing.service import OnlineService


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-uri",
        default=DEFAULT_MODEL_URI,
    )

    parser.add_argument(
        "--host",
        default="127.0.0.1",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
    )

    args = parser.parse_args()

    OnlineService.serve(
        args.model_uri,
        args.host,
        args.port,
    )


if __name__ == "__main__":
    main()