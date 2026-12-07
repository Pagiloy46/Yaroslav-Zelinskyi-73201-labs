# Lab 10: Deployment and MLOps

## 1. Objective

The objective of this laboratory was to deploy a trained Fashion-MNIST CNN model as a REST API, validate its functionality, measure inference performance under concurrent requests, implement automated testing, and explore monitoring and model drift detection.

## 2. Model Artifact and Input Schema

The deployed model is the Baseline CNN trained in Lab 7.

- Framework: PyTorch
- Dataset: Fashion-MNIST
- Number of classes: 10
- Input shape: 28 × 28 grayscale image
- Input type: float32
- Normalization: mean = 0.2860, standard deviation = 0.3530
- Output: probabilities for 10 classes

The model is loaded once during application startup rather than on every prediction request.

## 3. REST API Implementation

The application was implemented using FastAPI.

Available endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks application and model availability |
| `/predict` | POST | Returns the predicted class and class probabilities |

The prediction endpoint validates the input image dimensions and returns an HTTP 400 error for an invalid image shape.

The API was tested through the automatically generated Swagger interface.

## 4. Automated Testing

Automated tests were implemented using pytest and FastAPI TestClient.

The tests cover:

- Health endpoint response.
- Valid image prediction.
- Invalid image shape handling.
- Image preprocessing output shape.
- Preprocessing data type and finite values.
- Rejection of incorrectly shaped images.
- Model regression accuracy on 1,000 Fashion-MNIST test images.

Final test results:

**8 tests passed, 0 failed.**

The regression test uses an accuracy threshold of 85.8%, based on the Lab 7 baseline accuracy minus two percentage points.

The measured accuracy on the 1,000-image subset was 87.8%.

## 5. Load Testing with Locust

Load testing was performed using Locust against the locally deployed FastAPI service.

The experiment included concurrent user levels of 1, 10, 50, and 100.

Both `/health` and `/predict` endpoints were included in the workload.

### 5.1 Load Test Results

| Concurrent users | Requests | RPS | Median (ms) | p95 (ms) | p99 (ms) | Failures |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56 | 1.1 | 7 | 13 | 14 | 0% |
| 10 | 5,517 | 10.1 | 5 | 13 | 14 | 0% |
| 50 | 2,652 | 49.0 | 4 | 10 | 15 | 0% |
| 100 | 5,162 | 98.2 | 5 | 13 | 24 | 0% |

### 5.2 Analysis

The API handled all tested concurrency levels without recorded request failures.

Throughput increased with the number of concurrent users, reaching 98.2 requests per second at 100 users.

The p99 latency increased to 24 ms at the highest tested concurrency level. This indicates some additional response-time variation under heavier load, while overall latency remained relatively low.

The number of requests differs between runs because the tests were not all performed under identical effective durations and startup conditions. Therefore, throughput and latency percentiles are more useful for comparison than raw request counts.

## 6. Continuous Integration

A GitHub Actions workflow was configured to install project dependencies and execute automated tests.

The workflow is stored in:

`lab10/.github/workflows/ci.yml`

The purpose of the workflow is to run tests automatically whenever changes are pushed to the repository.

## 7. Monitoring and Drift Detection

The monitoring component records prediction request information, including:

- Request timestamp.
- Input data hash.
- Predicted class.
- Prediction confidence.
- Request latency.

The drift detection component compares incoming input distributions with a reference distribution.

The laboratory uses statistical monitoring to identify potential changes in incoming data. A drift warning can be generated when the statistical threshold is exceeded.

### 7.1 Retraining Policy

The proposed retraining policy is:

- Investigate a drift alert that persists for three consecutive days.
- Trigger model retraining if prediction accuracy decreases by more than 5%.
- Validate the new model before deployment.
- Keep the previous model available for rollback.

## 8. PyTorch vs ONNX Runtime

The PyTorch and ONNX models were compared using the same single-sample inference workload on CPU.

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| p50 latency | 1.3782 ms | 0.4990 ms |
| p95 latency | 1.7361 ms | 0.5361 ms |
| p99 latency | 2.0484 ms | 0.6849 ms |
| Model size | 4.805 MB | 4.804 MB |

ONNX Runtime achieved approximately 2.762× speedup compared with PyTorch in this experiment.

Numerical validation showed a maximum absolute output difference of 0.00000095, which is within the specified tolerance of 0.0001.

The results indicate that ONNX Runtime provided faster inference while preserving practically equivalent model outputs.

## 9. Energy and Carbon Estimation

CodeCarbon was used to estimate the environmental impact of model execution.

| Workload | Estimated emissions |
|---|---:|
| Training: one full epoch | 0.00000286 kg CO₂eq |
| Inference: one full test dataset pass | 0.00005512 kg CO₂eq |

These values are estimates rather than direct measurements of electrical consumption. They depend on hardware characteristics, runtime conditions, and the estimation methodology.

## 10. Limitations and Technical Debt

Two potential sources of technical debt were identified:

1. **Model and preprocessing dependency:** Changes to the model architecture or normalization parameters must remain synchronized with the API preprocessing implementation.
2. **Monitoring and retraining automation:** Drift detection currently provides monitoring information, but a production system would require a fully automated retraining, validation, and deployment pipeline.

Additional limitations include CPU-specific performance measurements, possible variation caused by background processes, and the limited duration of load tests.

## 11. Conclusion

The laboratory demonstrated the deployment of a Fashion-MNIST CNN model as a REST API using FastAPI.

The API passed all eight automated tests and handled load tests with up to 100 concurrent users without recorded failures.

ONNX Runtime achieved approximately 2.762× faster single-sample inference than PyTorch in the measured CPU experiment, with negligible numerical differences.

The laboratory also demonstrated basic monitoring, drift detection, and energy estimation concepts.

Overall, the experiment connected model development with deployment, automated testing, performance evaluation, and operational monitoring.