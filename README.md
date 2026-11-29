# Rental Price Prediction — MLOps Final Project

**Student:** John Chaaya  
**Course:** MLOps  
**Academic Year:** 2026

## 1. Project Overview

The objective of this project is to predict the nightly price of rental listings based on their characteristics, location, amenities and host information.

The project implements a complete MLOps system, including:

- Exploratory Data Analysis
- Data preprocessing
- Feature engineering
- Machine learning model training
- MLflow experiment tracking
- Model registry
- Champion–challenger model promotion
- Batch scoring
- Online serving with FastAPI
- Prediction logging
- Docker and Docker Compose
- CI/CD with GitHub Actions
- Data drift detection
- Continuous model promotion

Only the datasets provided in the course are used.

## 2. Project Structure

```text
mlops2026-john-chaaya/
├── .github/
│   └── workflows/
│       └── ci-cd.yml
├── src/
│   └── rental_pricing/
│       ├── __init__.py
│       ├── base.py
│       ├── preprocess.py
│       ├── features.py
│       ├── train.py
│       ├── model.py
│       ├── tracking.py
│       ├── promotion.py
│       ├── model_loader.py
│       ├── batch.py
│       ├── service.py
│       ├── prediction_log.py
│       ├── drift.py
│       └── continuous_promotion.py
├── scripts/
│   ├── eda.py
│   ├── preprocess.py
│   ├── features.py
│   ├── train.py
│   ├── prepare_drop2.py
│   ├── promote.py
│   ├── batch.py
│   ├── serve.py
│   ├── drift.py
│   └── continuous_promotion.py
├── tests/
│   ├── data/
│   │   └── sample.csv
│   ├── test_preprocess.py
│   ├── test_features.py
│   ├── test_train.py
│   ├── test_model.py
│   ├── test_promotion.py
│   ├── test_batch.py
│   ├── test_service.py
│   ├── test_prediction_log.py
│   └── test_drift.py
├── Dockerfile
├── .dockerignore
├── compose.yaml
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

The directories `data/`, `logs/`, `release/`, local MLflow databases and model artifacts are excluded from Git.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| uv | Dependency management |
| Pandas | Data processing |
| NumPy | Numerical calculations |
| Scikit-learn | Machine learning |
| CatBoost | Gradient boosting model |
| SciPy | Statistical drift detection |
| MLflow | Experiment tracking and model registry |
| FastAPI | Online prediction API |
| Uvicorn | API server |
| PostgreSQL | MLflow database in Docker |
| Adminer | Database administration |
| Docker | Containerization |
| Docker Compose | Service orchestration |
| GitHub Actions | CI/CD automation |
| GHCR | Docker image registry |
| Pytest | Unit testing |
| Ruff | Code quality checks |

## 4. Dataset

The project uses two datasets provided by the course.

| Dataset | Original rows | Cleaned rows |
|---|---:|---:|
| Drop 1 | 5,349 | 5,296 |
| Drop 2 | 4,934 | 4,885 |

The datasets contain rental listing information, including property characteristics, geographical coordinates, amenities, reviews and host information.

The target variable is `nightly_price`, expressed in credits.

The original data files must be placed in the following structure:

```text
data/
├── drop-1/
│   └── listings.csv
├── drop-2/
│   └── listings.csv
└── landmarks.csv
```

The original datasets are not committed to GitHub.

## 5. Data Preprocessing

The preprocessing stage performs the following operations:

- Standardizes categorical values.
- Handles missing and impossible values.
- Cleans inconsistent formatting.
- Removes repeated listing identifiers during training.
- Removes invalid target prices during training.
- Preserves every input row during prediction.

Training and prediction modes are separated to ensure that batch scoring returns one prediction for every input row.

## 6. Feature Engineering

The feature engineering stage produces 40 model features.

| Feature category | Number of features |
|---|---:|
| Original numerical features | 16 |
| Categorical features | 6 |
| Landmark distance features | 7 |
| Amenity features | 7 |
| Bathroom features | 2 |
| Date features | 2 |
| Total | 40 |

Euclidean distance is used to calculate the distance between each property and the seven landmarks.

Amenities are transformed into numerical indicators, and bathroom descriptions are converted into bathroom counts and shared bathroom indicators.

The identifiers `row_id` and `listing_key`, as well as the target `nightly_price`, are excluded from model inputs.

## 7. Model Training

Three machine learning model families were implemented using a shared training interface:

1. Linear Regression
2. Random Forest
3. CatBoost

The data is divided into 80% training and 20% validation using a fixed random seed of 42.

A median-price baseline is also calculated.

### Evaluation Metric

Mean Absolute Error (MAE) is the primary evaluation metric.

MAE measures the average absolute difference between predicted and actual rental prices.

MAE was selected because:

- It is easy to interpret in credits.
- It is less sensitive to extreme errors than RMSE.
- It is the evaluation metric used during the final defence.

RMSE and R² are also recorded to provide additional information about model performance.

### Drop 1 Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Median baseline | 53.07 | - | - |
| Linear Regression | 48.46 | 92.44 | 0.1920 |
| Random Forest | 40.11 | 91.14 | 0.2145 |
| CatBoost | 34.03 | 79.03 | 0.4094 |

CatBoost was selected as the initial champion because it achieved the lowest validation MAE.

### Drop 2 Development Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Median baseline | 61.78 | - | - |
| Linear Regression | 47.99 | 116.41 | 0.3833 |
| Random Forest | 43.60 | 114.80 | 0.4002 |
| CatBoost | 40.02 | 122.25 | 0.3198 |

CatBoost was selected as the challenger because it achieved the lowest validation MAE.

## 8. MLflow Experiment Tracking

MLflow is used to record:

- Model parameters
- Evaluation metrics
- Training and validation sizes
- Dataset version
- Git commit
- Trained model artifacts

Experiment name:

```text
Rental Price Prediction
```

Registered model name:

```text
rental-pricing
```

The model registry uses two aliases:

- `champion`: Current production model.
- `challenger`: Candidate model for promotion.

The registered model contains the preprocessing, feature engineering and prediction logic.

## 9. Champion–Challenger Promotion

An independent holdout containing 742 new listings from Drop 2 was created.

These listings were excluded from both models' training data.

Both models were evaluated on exactly the same holdout.

| Model | Holdout MAE |
|---|---:|
| Champion Version 1 | 32.38 |
| Challenger Version 2 | 29.71 |

The challenger reduced MAE by approximately 8.25%.

Version 2 was automatically promoted to champion.

A later continuous promotion execution created Version 3. It did not improve the MAE, so Version 2 remained the champion.

These are local development results, not hidden dataset results.

Registry version numbers may differ when the project is reproduced on a lab PC.

## 10. Local Installation

Install the project dependencies:

```powershell
uv sync --locked
```

Configure MLflow:

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
```

Start the optional MLflow dashboard:

```powershell
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Dashboard:

http://localhost:5000

## 11. Running the Pipeline Locally

The following commands are intended for reproducing the pipeline from a fresh environment. Do not retrain unnecessarily if a champion already exists.

### Exploratory Data Analysis

```powershell
uv run python scripts/eda.py
```

### Preprocessing

```powershell
uv run python scripts/preprocess.py --input data/drop-1/listings.csv --output data/processed/drop1.csv --training
```

```powershell
uv run python scripts/preprocess.py --input data/drop-2/listings.csv --output data/processed/drop2.csv --training
```

### Feature Engineering

```powershell
uv run python scripts/features.py --input data/processed/drop1.csv --output data/features/drop1.csv
```

```powershell
uv run python scripts/features.py --input data/processed/drop2.csv --output data/features/drop2.csv
```

### Train Initial Champion

```powershell
uv run python scripts/train.py --input data/features/drop1.csv --dataset drop1
```

### Prepare Drop 2 Holdout

```powershell
uv run python scripts/prepare_drop2.py
```

### Train Challenger

```powershell
uv run python scripts/train.py --input data/promotion/development.csv --dataset drop2
```

### Model Promotion

```powershell
uv run python scripts/promote.py
```

## 12. Batch Scoring

Batch scoring receives a CSV file and generates predictions using the current champion model.

Create a practice input file:

```powershell
uv run python -c "import pandas as pd; pd.read_csv('data/promotion/holdout.csv').drop(columns='nightly_price').to_csv('data/batch_input.csv', index=False)"
```

Run batch scoring:

```powershell
uv run python scripts/batch.py --input data/batch_input.csv --output data/predictions.csv
```

The default model URI is:

```text
models:/rental-pricing@champion
```

An explicit model URI can also be provided:

```powershell
uv run python scripts/batch.py --input data/batch_input.csv --output data/predictions.csv --model-uri models:/rental-pricing@champion
```

The output contains exactly two columns:

```csv
row_id,prediction
```

All input rows, including duplicates and dirty rows, are preserved in their original order.

### Local Batch Results

| Metric | Result |
|---|---:|
| Input rows | 742 |
| Predictions | 742 |
| MAE | 29.71 |
| Average processing time per row | 6.21 ms |

## 13. Online Serving

The online prediction service was implemented using FastAPI.

Start the service:

```powershell
uv run python scripts/serve.py
```

Swagger documentation:

http://localhost:8000/docs

Health endpoint:

http://localhost:8000/health

Prediction endpoint:

```text
POST /predict
```

Example JSON request:

```json
{
    "room": "Entire home/apt",
    "property": "Entire rental unit",
    "pos_x": -1729.1,
    "pos_y": 7803.1,
    "guests": 4,
    "bedrooms": 2,
    "beds": 2,
    "bath_desc": "1 bath",
    "amenities": "Wifi|Kitchen|TV|Washer",
    "rating": 4.8,
    "min_nights": 2,
    "host_superhost": "t",
    "instant_book": "t"
}
```

Create a JSON file from a sample listing:

```powershell
uv run python -c "import pandas as pd; import json; from pathlib import Path; listing = json.loads(pd.read_csv('data/batch_input.csv').head(1).to_json(orient='records'))[0]; Path('data/listing.json').write_text(json.dumps(listing), encoding='utf-8')"
```

Test the API using curl:

```powershell
curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@data/listing.json"
```

Observed result for the first batch listing:

```json
{
    "prediction": 57.15974729233881
}
```

The batch and online predictions matched for the same listing.

The API loads the model once at startup and must be restarted after a champion change.

## 14. Prediction Logging

Both batch scoring and online serving record every prediction.

Logs are stored in:

```text
logs/<run-id>/predictions.csv
```

Each batch execution or service start creates a separate log file.

| Column | Description |
|---|---|
| logged_at | Prediction timestamp |
| inputs | Original listing in JSON format |
| prediction | Predicted nightly price |
| model_name | Registered model name |
| model_version | Registered model version |
| model_alias | Model alias |
| latency_ms | Processing latency |

Predictions are appended without overwriting previous records.

When a model is loaded from a local folder, the model version and alias are empty.

CSV logging was chosen because it is simple, portable and permitted by the project requirements.

Batch latency measures total job processing time divided by the number of input rows, excluding prediction-log writing.

## 15. Docker and Docker Compose

Docker execution is intended for lab PCs.

The Compose stack contains the following services:

| Service | Purpose |
|---|---|
| db | PostgreSQL database |
| adminer | Database administration |
| mlflow | Experiment tracking and registry |
| eda | Exploratory Data Analysis |
| preprocess | Data preprocessing |
| features | Feature engineering |
| train | Model training |
| prepare-drop2 | Holdout preparation |
| promote | Model promotion |
| batch | Batch scoring |
| serve | Online prediction |
| drift | Data drift detection |
| continuous-promotion | Automated retraining and promotion |

The application Docker image uses Python 3.11 and uv.

The application image is published to:

```text
ghcr.io/johnchaaya/mlops2026-john-chaaya:latest
```

Persistent Docker volumes are used for PostgreSQL and MLflow artifacts.

The data, release and logs directories are mounted into the containers.

### Lab PC Setup

Clone the repository:

```powershell
git clone https://github.com/johnchaaya/mlops2026-john-chaaya.git
cd mlops2026-john-chaaya
git switch master
```

Copy the original course datasets into the `data/` directory.

Install the host Python dependencies for model export and verification:

```powershell
uv sync --locked
```

Validate the Compose configuration:

```powershell
docker compose config
```

Pull the Docker images:

```powershell
docker compose --profile jobs --profile serving pull
```

Start the infrastructure:

```powershell
docker compose up -d db adminer mlflow
```

Check the services:

```powershell
docker compose ps
```

MLflow dashboard:

http://localhost:5001

Adminer:

http://localhost:8080

Adminer connection:

- System: PostgreSQL
- Server: db
- Username: mlflow
- Password: mlflow
- Database: mlflow

These credentials are intended only for the local lab environment.

## 16. Running Jobs with Docker Compose

Run the following commands on a lab PC with a fresh registry.

### EDA

```powershell
docker compose run --rm eda
```

### Preprocessing

```powershell
docker compose run --rm preprocess --input data/drop-1/listings.csv --output data/processed/drop1.csv --training
```

```powershell
docker compose run --rm preprocess --input data/drop-2/listings.csv --output data/processed/drop2.csv --training
```

### Feature Engineering

```powershell
docker compose run --rm features --input data/processed/drop1.csv --output data/features/drop1.csv
```

```powershell
docker compose run --rm features --input data/processed/drop2.csv --output data/features/drop2.csv
```

### Train Initial Champion

```powershell
docker compose run --rm train --input data/features/drop1.csv --dataset drop1
```

### Prepare Holdout

```powershell
docker compose run --rm prepare-drop2
```

### Train Challenger

```powershell
docker compose run --rm train --input data/promotion/development.csv --dataset drop2
```

### Promote Model

```powershell
docker compose run --rm promote
```

### Batch Scoring

Create `data/batch_input.csv` using the command in Section 12.

```powershell
docker compose run --rm batch --input data/batch_input.csv --output data/predictions.csv
```

### Online Serving

```powershell
docker compose up -d serve
```

Access the API:

http://localhost:8000/docs

Test the API using the curl command in Section 13.

### Stop the Stack

```powershell
docker compose --profile jobs --profile serving down
```

Do not use `docker compose down -v` on the registry intended for the defence because it deletes persistent volumes.

## 17. CI/CD

GitHub Actions automates continuous integration and continuous delivery.

### Continuous Integration

CI runs on pull requests and pushes to `master`.

It performs:

- Installation of locked dependencies
- Ruff code quality checks
- Unit tests
- Preprocessing on a small synthetic dataset
- Verification of preprocessing output

### Continuous Delivery

CD runs after successful CI on pushes to `master`.

It performs:

- Docker image building
- Docker image smoke testing
- Authentication to GitHub Container Registry
- Docker image publishing

Two image tags are published:

- `latest`
- The corresponding Git commit SHA

The Docker image is built on GitHub's servers.

## 18. Testing

Run the code quality checks:

```powershell
uv run ruff check .
```

Run the unit tests:

```powershell
uv run pytest -v
```

### Local Test Results

| Component | Tests passed |
|---|---:|
| Preprocessing | 4 |
| Feature engineering | 6 |
| Model training | 3 |
| Model wrapper | 1 |
| Model promotion | 4 |
| Batch scoring | 4 |
| Online serving | 5 |
| Prediction logging | 3 |
| Drift detection | 5 |
| Total | 35 |

All 35 unit tests passed locally.

Ruff also passed successfully.

Two non-blocking dependency warnings remain concerning MLflow type hints and Starlette's HTTPX test client.

## 19. Bonus — Data Drift Detection

Data drift detection compares Drop 1 and Drop 2 using statistical tests.

- Numerical features: Kolmogorov–Smirnov test.
- Categorical features: Chi-square test.

A feature is flagged when its p-value is below 0.05.

Overall drift is detected when more than 20% of tested features are flagged.

### Local Execution

```powershell
uv run python scripts/drift.py
```

Check the exit code:

```powershell
echo $LASTEXITCODE
```

### Docker Execution

```powershell
docker compose run --rm drift
```

### Exit Codes

| Code | Meaning |
|---|---|
| 0 | No overall drift detected |
| 1 | Overall drift detected |
| 2 | Execution failure |

### Observed Results

| Metric | Result |
|---|---:|
| Tested features | 40 |
| Drifted features | 16 |
| Drift percentage | 40% |
| Drift threshold | 20% |
| Exit code | 1 |

The system successfully detected overall data drift.

The champion's descriptive MAE was 36.18 on Drop 1 and 27.31 on Drop 2.

These full-dataset MAEs are not independent evaluation results because the datasets contain training observations.

The statistical tests are exploratory monitoring indicators because the datasets overlap, some categories are rare and multiple features are tested.

## 20. Bonus — Continuous Promotion

Continuous promotion automates the complete challenger workflow:

1. Preprocess Drop 2.
2. Generate features.
3. Prepare the independent holdout.
4. Train and register a challenger.
5. Evaluate the champion and challenger.
6. Promote only if the challenger improves MAE.

An initial champion must already exist.

### Local Execution

```powershell
uv run python scripts/continuous_promotion.py
```

### Docker Execution

```powershell
docker compose run --rm continuous-promotion
```

The local continuous promotion test created Version 3.

Both Version 2 and Version 3 achieved approximately the same holdout MAE of 29.71.

The system correctly rejected Version 3 and retained Version 2.

Avoid unnecessary repeated retraining and evaluation on the same holdout.

## 21. Model Export and GitHub Release

The final model must be exported from the lab PC with the Docker Compose stack running.

Configure the host MLflow connection:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5001"
```

Check the current champion version:

```powershell
uv run python -c "from mlflow import MlflowClient; print(MlflowClient().get_model_version_by_alias('rental-pricing', 'champion').version)"
```

Export the champion.

The following commands replace the previous export. Back it up first if necessary.

```powershell
Remove-Item release -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path release/model
uv run mlflow artifacts download --artifact-uri "models:/rental-pricing@champion" --dst-path release/model
```

Verify the exported model:

```powershell
Test-Path release/model/MLmodel
```

If the result is False, inspect the downloaded folder and locate the MLmodel file:

```powershell
Get-ChildItem release -Recurse -Filter MLmodel
```

Ensure that the complete model directory is located at `release/model` before proceeding.

Test predictions using the exported model:

```powershell
docker compose run --rm batch --input data/batch_input.csv --output data/predictions_release.csv --model-uri release/model
```

Test predictions using the registered model:

```powershell
docker compose run --rm batch --input data/batch_input.csv --output data/predictions_registry.csv
```

Compare both outputs:

```powershell
uv run python -c "import pandas as pd; import numpy as np; a = pd.read_csv('data/predictions_release.csv'); b = pd.read_csv('data/predictions_registry.csv'); assert a['row_id'].equals(b['row_id']); np.testing.assert_allclose(a['prediction'], b['prediction']); print('Predictions match')"
```

Compress the model:

```powershell
Compress-Archive -Path release/model -DestinationPath release/model.zip -Force
```

Publish a GitHub Release with:

- Tag: model-v followed by the actual champion registry version.
- Title: Rental Price Prediction — Champion Model.
- Attachment: model.zip.

The model is published as a release asset and is not committed to Git.

## 22. Final Defence Instructions

Download `model.zip` from the published GitHub Release.

Extract the model:

```powershell
Remove-Item release/model -Recurse -Force -ErrorAction SilentlyContinue
Expand-Archive $HOME/Downloads/model.zip -DestinationPath release -Force
```

Verify the exported model:

```powershell
Test-Path release/model/MLmodel
```

Place the hidden dataset provided by the instructor inside the `data/` directory.

Replace `hidden.csv` with the actual filename if necessary.

Run batch scoring using the released model:

```powershell
docker compose run --rm batch --input data/hidden.csv --output data/hidden_predictions.csv --model-uri release/model
```

Run batch scoring using the registered champion:

```powershell
docker compose run --rm batch --input data/hidden.csv --output data/hidden_registry_predictions.csv
```

Verify that:

- Every input row has a prediction.
- The output contains row_id and prediction.
- The original row order is preserved.
- The logged champion version matches the published release tag.
- Prediction logs are generated correctly.

The instructor calculates the final MAE using the hidden dataset labels.

## 23. Git Workflow

Development follows a feature-branch workflow.

All changes are made on separate branches and merged into `master` using pull requests.

Conventional Commit messages are used.

Examples:

```text
feat(preprocess): implement data preprocessing
feat(features): implement feature engineering
feat(train): implement model training
feat(mlflow): integrate experiment tracking
feat(promote): implement automatic promotion
feat(batch): implement batch scoring
feat(serve): implement FastAPI
build(docker): configure Docker Compose
ci: configure automated testing
```

Development branches are preserved after merging.

## 24. Current Results and Verification Status

| Component | Result |
|---|---|
| Initial champion holdout MAE | 32.38 |
| Promoted champion holdout MAE | 29.71 |
| Champion improvement | 8.25% |
| Current local champion | CatBoost Version 2 |
| Model features | 40 |
| Independent holdout listings | 742 |
| Unit tests | 35/35 passed |
| Ruff | All checks passed |
| Batch scoring | Verified locally |
| Online serving | Verified locally |
| Prediction logging | Verified locally |
| Data drift detection | Verified locally |
| Continuous promotion | Verified locally |
| Docker Compose | Configuration prepared |
| Full Docker execution | Pending lab verification |
| Official model release | Pending lab export |

The original Experiment Tracking lab Compose configuration was unavailable. An equivalent stack was prepared using PostgreSQL, Adminer and MLflow.

Full Docker runtime verification and final model publication must be completed on a lab PC before submission.

## 25. Conclusion

This project implements a complete rental price prediction system covering data preparation, machine learning, experiment tracking, model lifecycle management, serving, monitoring and automated delivery.

CatBoost achieved the best observed MAE and was selected through an automated champion–challenger promotion process.

The project demonstrates reproducibility, modular architecture, automated testing and model management using modern MLOps tools.