# Lab 10: Deployment and MLOps

## Overview

This laboratory demonstrates the deployment of a trained Fashion-MNIST model as a REST API using FastAPI. It also covers automated testing, performance evaluation, continuous integration, request monitoring, drift detection, and retraining policies.

The model was trained in Lab 7 and is loaded once when the API starts.

## Model

- Dataset: Fashion-MNIST
- Input: 28 × 28 grayscale image
- Input data type: float32
- Number of output classes: 10
- Model parameters: 1,258,634
- Test accuracy: 87.80%
- Model checkpoint: `lab07/results/baseline_model.pth`

The model returns class probabilities, the predicted class, and prediction confidence.

## Project Structure

```text
lab10/
├── .github/
│   └── workflows/
│       └── ci.yml
├── configs/
│   └── config.yaml
├── logs/
├── results/
├── src/
│   ├── api.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── monitoring.py
│   └── drift_detection.py
├── tests/
│   ├── test_api.py
│   ├── test_preprocessing.py
│   └── test_regression.py
├── locustfile.py
├── requirements.txt
├── retraining_policy.md
└── report.md
```

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the API

From the repository root:

```bash
uvicorn lab10.src.api:app --host 127.0.0.1 --port 8000
```

The API documentation is available at:

`http://127.0.0.1:8000/docs`

## API Endpoints

### GET /health

Checks whether the service is running and the model has been loaded.

Example response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### POST /predict

Accepts a grayscale image with dimensions 28 × 28.

Example request:

```json
{
  "image": [
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0]
  ]
}
```

The example above is abbreviated. A real request must contain exactly 28 rows with 28 values each.

The response contains:
- `predicted_class`
- `confidence`
- `probabilities`

Invalid image dimensions or values outside the accepted range are rejected with a clear HTTP error.

## Running Tests

Run all automated tests:

```bash
pytest lab10/tests/ -v
```

The test suite covers:
- Image preprocessing and validation
- Health endpoint
- Valid prediction requests
- Invalid image shapes
- Model regression accuracy

## Load Testing

Locust is used to evaluate API performance under concurrent requests.

Start the API first, then run:

```bash
locust -f lab10/locustfile.py --host http://127.0.0.1:8000
```

Open the Locust web interface and configure the number of users and spawn rate.

## CI/CD

GitHub Actions automatically installs dependencies and runs the test suite on pushes and pull requests to the `main` and `master` branches.

The workflow is located at:

`.github/workflows/ci.yml`

The final CI run completed successfully with all 8 tests passing.

## Monitoring and Drift Detection

The project includes request monitoring and drift detection components.

Request monitoring records operational information such as timestamps, input identifiers, predictions, confidence values, and inference latency.

Drift detection compares incoming input data with a reference distribution. Statistical thresholds are used to identify potentially significant changes.

The retraining conditions and monitoring policy are documented in `retraining_policy.md`.

## Results

The deployed service successfully loaded the trained model, returned predictions, and passed the automated test suite.

The final CI workflow completed successfully. Load-testing measurements and model performance results are documented in `report.md`.
