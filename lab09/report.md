# Lab 9: Benchmarking and Acceleration Concepts

## 1. Introduction

The objective of this laboratory was to benchmark a convolutional neural network trained on Fashion-MNIST and investigate several performance and efficiency concepts.

The experiments included single-sample inference latency, throughput scaling, CPU thread scaling, a Roofline-style performance analysis, energy and carbon estimation, and a comparison between PyTorch and ONNX Runtime.

The pretrained CNN from Lab 7 and its ONNX export from Lab 8 were used.

## 2. Experimental environment

| Component | Specification |
|---|---|
| CPU | 12th Gen Intel Core i5-12500H |
| Physical cores reported | 12 |
| Logical processors | 16 |
| Maximum clock speed reported | 2500 MHz |
| Execution device | CPU |
| Python | 3.11 |
| Dataset | Fashion-MNIST |
| Input shape | 1 × 1 × 28 × 28 |
| Number of classes | 10 |

All main inference experiments were performed on CPU.

## 3. Single-sample latency

The first experiment measured single-sample inference latency.

Configuration:
- Batch size: 1.
- Warm-up iterations: 10.
- Measurement repetitions: 100.
- Random seed: 42.

### Results

| Metric | Measured value |
|---|---:|
| Cold-start latency | 43.8059 ms |
| Mean latency | 1.3658 ms |
| p50 latency | 1.2960 ms |
| p95 latency | 1.6734 ms |
| p99 latency | 1.8050 ms |
| Minimum latency | 1.2465 ms |
| Maximum latency | 1.8828 ms |
| Throughput | 732.16 samples/sec |

The cold-start latency was substantially higher than normal inference latency. This is expected because the first execution includes additional initialization and runtime overhead.

After warm-up, the median latency was approximately 1.30 ms.

## 4. Throughput versus batch size

The second experiment evaluated throughput using batch sizes from 1 to 128.

### Results

| Batch size | Throughput (samples/sec) | Total time (sec) |
|---:|---:|---:|
| 1 | 689.90 | 14.495 |
| 2 | 734.44 | 13.616 |
| 4 | 612.89 | 16.316 |
| 8 | 632.89 | 15.800 |
| 16 | 851.06 | 11.750 |
| 32 | 882.47 | 11.332 |
| 64 | 856.46 | 11.676 |
| 128 | 862.51 | 11.594 |

The highest measured throughput was 882.47 samples/sec at batch size 32.

Increasing the batch size initially improved throughput, but performance stopped improving significantly after batch size 32.

Small fluctuations between measurements may be caused by data-loading overhead, CPU scheduling, and system activity.

The experiment measured the complete DataLoader and inference pipeline, not only the model's forward pass.

## 5. CPU thread scaling

The third performance experiment evaluated the effect of CPU thread count.

The model was evaluated using a fixed batch size of 128, with direct forward-pass measurements.

### Results

| Threads | Throughput (samples/sec) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 943.22 | 1.00× | 100.0% |
| 2 | 1730.91 | 1.84× | 91.8% |
| 4 | 2488.12 | 2.64× | 65.9% |
| 8 | 2757.49 | 2.92× | 36.5% |
| 12 | 3181.43 | 3.37× | 28.1% |

Using more CPU threads improved inference throughput.

However, scaling was not linear. The increase from one to two threads was particularly effective, while additional threads provided smaller improvements.

The twelve-thread configuration achieved the highest measured throughput, but its parallel efficiency was only 28.1% relative to ideal linear scaling.

Possible reasons include memory limitations, parallelization overhead, and CPU resource contention.

## 6. Roofline-style experiment

The Roofline-style experiment compared matrix multiplication with element-wise addition.

### Matrix multiplication

| Matrix size | Time (sec) | Performance (GFLOP/s) |
|---:|---:|---:|
| 128 × 128 | 0.0001 | 33.7488 |
| 256 × 256 | 0.0002 | 161.8954 |
| 512 × 512 | 0.0010 | 274.3336 |
| 1024 × 1024 | 0.0038 | 563.2774 |
| 2048 × 2048 | 0.0448 | 383.5780 |

The highest measured performance was 563.2774 GFLOP/s for a 1024 × 1024 matrix.

The performance decreased for the largest matrix. This may be related to cache behavior, memory traffic, and CPU execution characteristics.

The very short execution times for small matrices make their calculated GFLOP/s values particularly sensitive to timer resolution and measurement overhead.

### Element-wise addition

| Metric | Value |
|---|---:|
| Number of elements | 10,000,000 |
| Execution time | 0.0050 sec |
| Estimated memory bandwidth | 24.1220 GB/s |

Matrix multiplication performs many arithmetic operations relative to the amount of data transferred. It is therefore primarily compute-bound.

Element-wise addition performs relatively little computation for each element transferred. It is therefore more dependent on memory bandwidth and is classified as memory-bound.

The measured results are workload-specific estimates and should not be interpreted as the theoretical maximum performance of the processor.

## 7. Energy and carbon estimation

CodeCarbon was used to estimate emissions for one training epoch and one complete inference pass.

### Results

| Workload | Result |
|---|---:|
| Training average loss | 0.4380 |
| Training emissions | 0.00000286 kg CO2eq |
| Test accuracy | 87.80% |
| Inference emissions | 0.00005512 kg CO2eq |

The training experiment processed the Fashion-MNIST training dataset for one epoch. The inference experiment processed the complete test dataset.

These figures are software-based estimates rather than direct electricity-meter measurements. Their small magnitude means they should be interpreted cautiously.

The measured inference emissions were higher than the training emissions in these runs. This result is specific to the measured execution sessions and does not establish a general relationship between training and inference energy consumption.

## 8. PyTorch versus ONNX Runtime

The final experiment compared PyTorch and ONNX Runtime under controlled CPU inference conditions.

Configuration:
- Batch size: 1.
- Warm-up iterations: 10.
- Measurement repetitions: 100.
- PyTorch CPU threads: 1.
- ONNX Runtime intra-op threads: 1.
- ONNX Runtime inter-op threads: 1.

### Results

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| p50 latency | 1.3782 ms | 0.4990 ms |
| p95 latency | 1.7361 ms | 0.5361 ms |
| p99 latency | 2.0484 ms | 0.6849 ms |
| Model size | 4.805 MB | 4.804 MB |

The ONNX Runtime median latency was approximately 2.762 times lower than the PyTorch median latency.

### Numerical validation

| Metric | Value |
|---|---:|
| Maximum absolute error | 0.00000095 |
| Allowed tolerance | 0.0001 |
| Outputs match | True |

The numerical difference was well below the specified tolerance. This indicates that the ONNX export preserved the model's numerical outputs within the required limit.

The observed speedup is promising, but the experiment used one benchmark series. Additional independent sessions would be required to determine whether the difference consistently exceeds run-to-run variation.

## 9. Efficiency analysis

The results can be organized using four efficiency pillars.

| Efficiency pillar | Evidence from the experiment | Interpretation |
|---|---|---|
| Data | Fashion-MNIST, fixed input shape, controlled batch sizes | Data loading contributes to complete pipeline performance |
| Model | Same pretrained CNN used for PyTorch and ONNX | Runtime representation affects inference performance |
| Compute | Matrix multiplication and CPU thread scaling | More threads improve throughput, but scaling is sublinear |
| Energy | CodeCarbon training and inference estimates | Energy and emissions should be considered alongside speed |

The experiments demonstrate that optimizing only model computation is not sufficient. Data loading, memory behavior, CPU parallelism, and runtime overhead also influence total performance.

## 10. Conclusion

This laboratory demonstrated several important benchmarking and acceleration concepts.

The single-sample CNN inference achieved a median latency of 1.2960 ms. Throughput reached its highest measured value of 882.47 samples/sec at batch size 32. Increasing CPU threads improved throughput up to 3181.43 samples/sec with twelve threads, although the speedup was sublinear.

The Roofline-style experiment showed the difference between compute-intensive matrix multiplication and memory-dependent element-wise addition.

CodeCarbon provided estimates of training and inference emissions, illustrating how energy efficiency can be included in model evaluation.

Finally, ONNX Runtime achieved a median inference latency of 0.4990 ms compared with 1.3782 ms for PyTorch. The maximum numerical error was only 0.00000095, below the required tolerance of 0.0001.

Overall, the experiments show that deployment performance depends on the model, runtime, batch size, CPU configuration, memory behavior, and measurement methodology. A reliable benchmark should report both performance and measurement limitations rather than relying on a single timing result.
