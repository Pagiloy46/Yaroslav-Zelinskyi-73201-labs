# Lab 9: Benchmarking and Acceleration Concepts

## Overview

This laboratory evaluates the performance and efficiency of a Fashion-MNIST convolutional neural network (CNN). The experiments cover inference latency, throughput, CPU thread scaling, compute and memory workloads, energy estimation, and runtime comparison between PyTorch and ONNX Runtime.

The benchmark uses a pretrained CNN from Lab 7 and an exported ONNX model from Lab 8.

## Hardware and software

**Hardware**
- CPU: 12th Gen Intel Core i5-12500H
- Reported physical cores: 12
- Logical processors: 16
- Reported maximum clock speed: 2500 MHz
- Device used for experiments: CPU

**Software**
- Python 3.11
- PyTorch
- torchvision
- ONNX Runtime
- NumPy
- Matplotlib
- CodeCarbon
- PyYAML

## Project structure

```text
lab09/
├── configs/
│   └── config.yaml
├── plots/
│   ├── latency_histogram.png
│   ├── throughput_vs_batch_size.png
│   ├── latency_per_sample_vs_batch_size.png
│   ├── thread_speedup.png
│   ├── thread_throughput.png
│   ├── roofline_compute.png
│   └── arithmetic_intensity.png
├── results/
│   ├── benchmark_protocol.json
│   ├── latency_results.csv
│   ├── latency_summary.csv
│   ├── throughput_results.csv
│   ├── thread_scaling.csv
│   ├── roofline_results.csv
│   ├── training_emissions.csv
│   ├── inference_emissions.csv
│   └── runtime_comparison.csv
├── src/
│   ├── benchmark_protocol.py
│   ├── latency_benchmark.py
│   ├── throughput_benchmark.py
│   ├── thread_scaling.py
│   ├── roofline.py
│   ├── energy_benchmark.py
│   └── runtime_comparison.py
├── benchmark_protocol.md
├── README.md
└── report.md
```

The exact contents of the results and plots directories depend on successfully executed experiments.

## Installation

Activate the project virtual environment and install the required packages:

```bash
pip install torch torchvision numpy matplotlib pyyaml onnx onnxruntime codecarbon
```

## Running the experiments

Run the scripts from the project root directory:

```bash
python lab09/src/benchmark_protocol.py
python lab09/src/latency_benchmark.py
python lab09/src/throughput_benchmark.py
python lab09/src/thread_scaling.py
python lab09/src/roofline.py
python lab09/src/energy_benchmark.py
python lab09/src/runtime_comparison.py
```

The benchmark protocol and configuration files define the experiment settings. Results are saved in `lab09/results/`, while generated plots are saved in `lab09/plots/`.

## Main findings

- Single-sample PyTorch inference achieved a median latency of 1.2960 ms.
- The highest measured throughput in the batch-size experiment was 882.47 samples/sec at batch size 32.
- CPU thread scaling improved throughput from 943.22 samples/sec with one thread to 3181.43 samples/sec with twelve threads.
- Matrix multiplication reached a measured peak of 563.2774 GFLOP/s for the tested matrix sizes.
- Element-wise addition achieved an estimated memory bandwidth of 24.1220 GB/s.
- CodeCarbon estimated emissions for one training epoch and one inference pass.
- ONNX Runtime achieved a median latency of 0.4990 ms, compared with 1.3782 ms for PyTorch, with a maximum numerical difference of 0.00000095.

## Notes and limitations

Measurements depend on CPU frequency, temperature, background processes, memory behavior, and runtime overhead.

Throughput measurements include DataLoader overhead. Thread-scaling measurements use direct model inference without a DataLoader. Roofline measurements are approximate, particularly for very small matrices. CodeCarbon values are estimates rather than direct electricity-meter readings.

The PyTorch-versus-ONNX comparison uses one measured series with 10 warm-up iterations and 100 repetitions. Independent repeated benchmark sessions would be needed to establish statistical significance.

See `report.md` for detailed results and interpretation, and `benchmark_protocol.md` for the measurement methodology.
