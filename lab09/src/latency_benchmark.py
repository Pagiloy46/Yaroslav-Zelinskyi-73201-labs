
import sys
import time
import yaml
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "lab07" / "src"))

from models import BaselineCNN

CONFIG_PATH = ROOT / "lab09" / "configs" / "config.yaml"
RESULTS_DIR = ROOT / "lab09" / "results"
PLOTS_DIR = ROOT / "lab09" / "plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

torch.manual_seed(config["project"]["seed"])
torch.set_num_threads(1)

device = torch.device("cpu")

# Load model
model_path = ROOT / config["models"]["pytorch_checkpoint"]

model = BaselineCNN(num_classes=10)
state_dict = torch.load(
    model_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

# Single sample
x = torch.randn(1, 1, 28, 28)

warmup = config["benchmark"]["warmup_iterations"]
repetitions = config["benchmark"]["repetitions"]

# Cold-start measurement
start = time.perf_counter()

with torch.inference_mode():
    model(x)

cold_start_ms = (time.perf_counter() - start) * 1000

# Warm-up
with torch.inference_mode():
    for _ in range(warmup):
        model(x)

# Latency measurements
latencies = []

with torch.inference_mode():
    for _ in range(repetitions):
        start = time.perf_counter()
        model(x)
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

latencies = np.array(latencies)

p50 = np.percentile(latencies, 50)
p95 = np.percentile(latencies, 95)
p99 = np.percentile(latencies, 99)

mean_latency = np.mean(latencies)
min_latency = np.min(latencies)
max_latency = np.max(latencies)

throughput = 1000 / mean_latency

print("\n========== LATENCY RESULTS ==========")
print(f"Cold-start latency: {cold_start_ms:.4f} ms")
print(f"Mean latency:       {mean_latency:.4f} ms")
print(f"Median (p50):       {p50:.4f} ms")
print(f"p95 latency:        {p95:.4f} ms")
print(f"p99 latency:        {p99:.4f} ms")
print(f"Minimum latency:    {min_latency:.4f} ms")
print(f"Maximum latency:    {max_latency:.4f} ms")
print(f"Throughput:         {throughput:.2f} samples/sec")
print("=====================================")

# Save CSV
csv_path = RESULTS_DIR / "latency_results.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(["iteration", "latency_ms"])

    for i, latency in enumerate(latencies, start=1):
        writer.writerow([i, latency])

# Save summary
summary_path = RESULTS_DIR / "latency_summary.csv"

with open(summary_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "cold_start_ms",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "min_ms",
        "max_ms",
        "throughput_samples_sec"
    ])

    writer.writerow([
        cold_start_ms,
        mean_latency,
        p50,
        p95,
        p99,
        min_latency,
        max_latency,
        throughput
    ])

# Histogram
plt.figure(figsize=(9, 5))
plt.hist(latencies, bins=20, edgecolor="black")
plt.axvline(p50, linestyle="--", label=f"p50: {p50:.3f} ms")
plt.axvline(p95, linestyle="--", label=f"p95: {p95:.3f} ms")
plt.axvline(p99, linestyle="--", label=f"p99: {p99:.3f} ms")

plt.xlabel("Latency (ms)")
plt.ylabel("Frequency")
plt.title("Single-sample CNN Inference Latency")
plt.legend()
plt.tight_layout()

plot_path = PLOTS_DIR / "latency_histogram.png"
plt.savefig(plot_path, dpi=150)
plt.close()

print("\nSaved:")
print(csv_path)
print(summary_path)
print(plot_path)
