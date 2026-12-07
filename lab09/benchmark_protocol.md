# Benchmark Protocol

## 1. Objective

The purpose of this protocol is to provide controlled and reproducible measurements for the Fashion-MNIST CNN benchmark.

The experiments evaluate:
- Single-sample inference latency.
- Throughput at different batch sizes.
- CPU thread scaling.
- Compute performance and memory bandwidth.
- Energy and carbon-emission estimates.
- PyTorch and ONNX Runtime performance.

## 2. Hardware and environment

- CPU: 12th Gen Intel Core i5-12500H.
- Reported physical cores: 12.
- Logical processors: 16.
- Reported maximum clock speed: 2500 MHz.
- Execution device: CPU.
- Python version: 3.11.
- PyTorch and ONNX Runtime are used for model inference.

The exact CPU frequency during each experiment may vary because of power management and thermal behavior.

## 3. Model and dataset

The benchmark uses the pretrained `BaselineCNN` model from Lab 7.

Input:
- Dataset: Fashion-MNIST.
- Image dimensions: 28 × 28.
- Number of channels: 1.
- Number of classes: 10.
- Input tensor shape for single-sample inference: `(1, 1, 28, 28)`.

The model is loaded from the Lab 7 checkpoint. The ONNX model is loaded from the Lab 8 export.

## 4. Latency benchmark

The latency experiment measures single-sample inference.

Protocol:
- Batch size: 1.
- Warm-up iterations: 10.
- Measurement repetitions: 100.
- Random seed: 42.
- Device: CPU.

Reported metrics:
- p50: median latency.
- p95: 95th percentile latency.
- p99: 99th percentile latency.
- Mean, minimum, and maximum latency.
- Throughput.

The first inference is also recorded separately as cold-start latency.

## 5. Throughput benchmark

The throughput experiment evaluates the following batch sizes:

`[1, 2, 4, 8, 16, 32, 64, 128]`

The complete Fashion-MNIST test dataset is processed for each batch size.

Throughput is calculated as:

`throughput = total_samples / elapsed_time`

The experiment also records average batch latency and average elapsed time per sample.

The elapsed time includes DataLoader overhead, so the results represent the complete data-loading and inference pipeline rather than isolated model execution.

## 6. CPU thread scaling

The thread-scaling experiment uses a fixed batch size of 128 and tests:

`[1, 2, 4, 8, 12]`

The benchmark performs warm-up iterations before timing repeated forward passes.

Speedup is calculated as:

`speedup = throughput_with_N_threads / throughput_with_1_thread`

Parallel efficiency is calculated as:

`efficiency = speedup / N * 100%`

The measurements use direct model inference without DataLoader overhead.

## 7. Roofline-style experiment

Two workloads are evaluated.

### Matrix multiplication

Matrix sizes:

`[128, 256, 512, 1024, 2048]`

The estimated floating-point performance is calculated as:

`FLOP/s = 2 * N^3 / time`

### Element-wise addition

The experiment processes 10,000,000 float32 elements.

Estimated memory traffic includes:
- Reading the first input array.
- Reading the second input array.
- Writing the output array.

The estimated memory bandwidth is:

`bandwidth = 3 * 4 * N / time`

Matrix multiplication is expected to be more compute-intensive, while element-wise addition has relatively low arithmetic intensity and is more dependent on memory bandwidth.

## 8. Energy and carbon estimation

CodeCarbon is used to estimate emissions for two workloads:

1. One complete training epoch on the Fashion-MNIST training dataset.
2. One complete inference pass over the Fashion-MNIST test dataset.

The measurements are performed separately and saved as CSV files.

The reported emissions are estimates. They should not be interpreted as direct measurements from a physical electricity meter.

## 9. PyTorch versus ONNX Runtime

Both runtimes are evaluated under the following conditions:

- CPU execution.
- Single-sample input.
- Batch size: 1.
- Warm-up iterations: 10.
- Measurement repetitions: 100.
- PyTorch CPU threads: 1.
- ONNX Runtime intra-op threads: 1.
- ONNX Runtime inter-op threads: 1.

The maximum absolute numerical difference between model outputs is calculated.

The comparison reports p50, p95, p99 latency and model size.

## 10. Controlled conditions and limitations

The following conditions are applied where possible:
- The same pretrained model weights are used.
- The same input shape is used.
- CPU execution is used for runtime comparisons.
- Warm-up iterations are performed before timing.
- A fixed random seed is used.
- Unnecessary applications should be closed during measurement.
- The laptop should be connected to power.

Potential sources of variation include:
- CPU frequency scaling.
- Thermal throttling.
- Background processes.
- Memory and cache behavior.
- DataLoader overhead.
- Runtime initialization.

Results should therefore be interpreted as measurements from a specific machine and environment, not universal hardware performance guarantees.
