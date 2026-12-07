# Model Monitoring and Retraining Policy

## 1. Purpose

This document defines the monitoring and retraining policy for the deployed Fashion-MNIST classification model.

The goal is to detect changes in incoming data, identify possible model degradation, and establish clear conditions for retraining.

## 2. Request Logging

Every prediction request should generate a monitoring record containing:

- Request timestamp
- Input hash or identifier
- Predicted class
- Prediction confidence
- Inference latency

Logs are stored in JSON Lines format:

`lab10/logs/requests.jsonl`

Each line represents one request.

Example structure:

```json
{
  "timestamp": "2026-12-07T12:00:00",
  "input_hash": "example_hash",
  "prediction": 5,
  "confidence": 0.87,
  "latency_ms": 6.1
}
```

The example is illustrative.

## 3. Drift Detection

Incoming input data should be compared with the reference training distribution.

The project uses statistical drift detection criteria.

### KS Test

The Kolmogorov-Smirnov test compares two distributions.

An alert condition is:

`p-value < 0.01`

A sufficiently small p-value indicates a statistically significant difference between the compared distributions.

### Population Stability Index

PSI measures the difference between reference and current distributions.

An alert condition is:

`PSI > 0.2`

Either condition can trigger a drift alert.

## 4. Drift Simulation

A drift simulation can be performed by modifying incoming image values, for example by shifting pixel intensity distributions.

The modified data is then compared with the reference distribution.

The expected result is a drift alert when the configured statistical threshold is exceeded.

## 5. Retraining Triggers

Retraining should be initiated when at least one of the following conditions is met:

1. Drift alerts are detected for three consecutive days.
2. Model accuracy decreases by more than 5% compared with the reference accuracy.

The reference model accuracy is 87.80%.

A relative decrease of 5% corresponds to approximately 83.41% accuracy. If the project uses a five-percentage-point interpretation instead, the corresponding threshold is 82.80%. The evaluation procedure should use one interpretation consistently.

## 6. Retraining Procedure

When a retraining trigger occurs:

1. Collect and validate recent data.
2. Check the quality and labels of the new dataset.
3. Retrain the model using the approved training pipeline.
4. Evaluate the new model on a fixed test dataset.
5. Run preprocessing, API, and regression tests.
6. Compare accuracy, latency, and model size with the current model.
7. Deploy the new model only if it passes the acceptance criteria.
8. Keep the previous model available for rollback.

## 7. Deployment Acceptance Criteria

A new model must:

- Pass all automated tests.
- Meet the required regression accuracy threshold.
- Accept the expected 28 × 28 float32 input format.
- Return valid probabilities for all 10 classes.
- Maintain acceptable inference latency.
- Be stored with a clear model version.

## 8. Technical Debt and Future Improvements

The current laboratory implementation is a prototype. The following improvements would make it more suitable for production:

- Use a model registry to manage model versions and support rollback.
- Store logs in centralized monitoring infrastructure.
- Add automated alert notifications.
- Schedule regular model quality evaluations.
- Track model performance across different input data segments.

## 9. Policy Summary

The model should be monitored continuously.

A drift alert lasting three consecutive days or an accuracy decrease greater than 5% should initiate the retraining review process.

A new model must pass validation and regression tests before replacing the currently deployed model.
