# Lab 10 Report: Deployment and MLOps

## 1. Objective

The objective of this laboratory was to deploy a trained Fashion-MNIST classification model as a REST API and implement basic MLOps practices.

The work included model loading, API development, automated testing, performance evaluation, CI/CD configuration, request monitoring, and drift detection.

## 2. Model and Input Schema

The final model was reused from Lab 7.

| Property | Value |
|---|---|
| Dataset | Fashion-MNIST |
| Input shape | 28 × 28 |
| Input type | float32 |
| Output classes | 10 |
| Number of parameters | 1,258,634 |
| Test accuracy | 87.80% |
| Model file | `baseline_model.pth` |

The API accepts normalized grayscale images and returns class probabilities, the predicted class, and confidence.

The model is loaded once during application startup rather than being reloaded for every request.

## 3. REST API

The service was implemented using FastAPI.

Two main endpoints were created:

- `GET /health` checks service availability and model initialization.
- `POST /predict` accepts an image and returns a classification result.

Input validation checks the image dimensions and value range. Invalid input is rejected with an HTTP error instead of being passed to the model.

The API was tested through the automatically generated Swagger interface at `/docs`.

Both valid and invalid requests were tested successfully.

## 4. Automated Testing

Pytest was used to validate the application.

The test suite included:

- Health endpoint test
- Valid prediction test
- Invalid image shape test
- Image preprocessing tests
- Data type and finite-value validation
- Regression accuracy test

**Final result: 8 tests passed.**

The regression test evaluated 1,000 fixed Fashion-MNIST test images. The measured accuracy was 87.80%, exceeding the configured minimum threshold of 85.80%.

## 5. Performance Evaluation

The API was evaluated using Locust with concurrent virtual users.

The following measurements were recorded during the final completed load-test run:

| Metric | GET /health | POST /predict | Aggregated |
|---|---:|---:|---:|
| Requests | 1,335 | 1,317 | 2,652 |
| Failures | 0 | 0 | 0 |
| Median latency | 2 ms | 5 ms | 4 ms |
| p95 latency | 8 ms | 12 ms | 10 ms |
| p99 latency | 13 ms | 16 ms | 15 ms |
| Average latency | 2.90 ms | 6.10 ms | 4.49 ms |
| Maximum latency | 24 ms | 21 ms | 24 ms |

The test completed without failed requests.

The prediction endpoint had higher latency than the health endpoint because it performs model inference.

## 6. CI/CD Pipeline

A GitHub Actions workflow was configured to run automatically on pushes and pull requests.

The workflow performs the following operations:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs project dependencies.
4. Runs the automated test suite.

The final workflow execution completed successfully.

**CI result: 8 passed, 0 failed.**

The successful GitHub Actions run confirms that the tests can execute in the remote CI environment, not only on the local machine.

## 7. Monitoring and Drift Detection

The project contains separate components for request monitoring and input drift detection.

The monitoring design records request information, including timestamps, input identifiers, predictions, confidence values, and inference latency.

Drift detection compares incoming input distributions with the reference data distribution using statistical methods.

The configured alert criteria are:

- KS-test p-value below 0.01
- Population Stability Index (PSI) above 0.2

These thresholds are used to identify potentially significant changes in incoming data.

## 8. Retraining Policy

Retraining should be considered when either of the following conditions occurs:

- A drift alert remains active for three consecutive days.
- Model accuracy decreases by more than 5% compared with the reference performance.

Before deploying a retrained model, it should pass the same regression tests and performance checks as the current model.

Further details are provided in `retraining_policy.md`.

## 9. Technical Debt

Two potential sources of technical debt were identified:

1. **Model version management:** The current deployment relies on a checkpoint stored in the repository. A dedicated model registry would provide better versioning and rollback capabilities.
2. **Monitoring infrastructure:** Local JSONL logging is suitable for a laboratory prototype, but a production system would benefit from centralized log storage, dashboards, and automated alert delivery.

## 10. Conclusion

The Fashion-MNIST model was successfully deployed as a FastAPI service.

The API supports health checks and image predictions, validates incoming data, and passed all 8 automated tests. The load test completed with zero failed requests and an aggregated p95 latency of 10 ms.

GitHub Actions successfully executed the test suite after the model checkpoint was added to the repository.

The laboratory demonstrated the main stages of a basic MLOps workflow, from model deployment and testing to performance evaluation and monitoring design.
