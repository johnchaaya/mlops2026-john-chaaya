import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4


class PredictionLogger:
    COLUMNS = (
        "logged_at",
        "inputs",
        "prediction",
        "model_name",
        "model_version",
        "model_alias",
        "latency_ms",
    )

    def __init__(self, log_dir="logs"):
        # Create a unique folder for every run
        timestamp = datetime.now(UTC).strftime(
            "%Y%m%d_%H%M%S"
        )

        run_id = f"{timestamp}_{uuid4().hex[:8]}"

        directory = Path(log_dir) / run_id
        directory.mkdir(parents=True, exist_ok=False)

        self.path = directory / "predictions.csv"
        self.lock = Lock()

        # Create the CSV header
        with self.path.open(
            "x", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=self.COLUMNS
            )
            writer.writeheader()

    def log(self, inputs, predictions, loaded, latency_ms):
        # Convert inputs to JSON-compatible records
        records = json.loads(
            inputs.to_json(
                orient="records",
                date_format="iso",
            )
        )

        with self.lock, self.path.open(
            "a", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=self.COLUMNS
            )

            for record, prediction in zip(
                records, predictions, strict=True
            ):
                writer.writerow({
                    "logged_at": datetime.now(
                        UTC
                    ).isoformat(),
                    "inputs": json.dumps(
                        record, ensure_ascii=False
                    ),
                    "prediction": float(prediction),
                    "model_name": loaded.model_name,
                    "model_version": loaded.model_version,
                    "model_alias": loaded.model_alias,
                    "latency_ms": round(latency_ms, 4),
                })