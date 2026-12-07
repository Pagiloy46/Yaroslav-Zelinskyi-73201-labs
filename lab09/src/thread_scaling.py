
import sys
import yaml
import csv
import time
import torch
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

device = torch.device("cpu")

# Load model
model_path = ROOT / config["models"]["pytorch_checkpoint"]

model = BaselineCNN(num_classes=10)
model.load_state_dict(
    torch.load(model_path, map_location=device, weights_only=True)
)
model.eval()

# Fixed batch for all experiments
batch_size = 128
x = torch.randn(batch_size, 1, 28, 28)

warmup = config["benchmark"]["warmup_iterations"]
repetitions = config["benchmark"]["repetitions"]

max_threads = torch.get_num_threads()

thread_counts = sorted(set(
    config["benchmark"]["thread_counts"] + [max_threads]
))

results = []
baseline_throughput = None

print("\n========== CPU THREAD SCALING ==========")
print("Maximum available PyTorch threads:", max_threads)

for num_threads in thread_counts:
    torch.set_num_threads(num_threads)

    # Warm-up
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)

    # Benchmark
    start = time.perf_counter()

    with torch.inference_mode():
        for _ in range(repetitions):
            model(x)

    elapsed = time.perf_counter() - start

    total_samples = batch_size * repetitions
    throughput = total_samples / elapsed
    latency_ms = elapsed / repetitions * 1000

    if num_threads == 1:
        baseline_throughput = throughput

    speedup = throughput / baseline_throughput

    ideal_speedup = float(num_threads)
    efficiency = speedup / ideal_speedup * 100

    results.append({
        "threads": num_threads,
        "throughput_samples_sec": throughput,
        "latency_per_batch_ms": latency_ms,
        "speedup": speedup,
        "ideal_speedup": ideal_speedup,
        "parallel_efficiency_percent": efficiency
    })

    print(
        f"Threads: {num_threads:2d} | "
        f"Throughput: {throughput:10.2f} samples/sec | "
        f"Speedup: {speedup:.2f}x | "
        f"Efficiency: {efficiency:.1f}%"
    )

# Save CSV
csv_path = RESULTS_DIR / "thread_scaling.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Speedup plot
plt.figure(figsize=(9, 5))

plt.plot(
    [r["threads"] for r in results],
    [r["speedup"] for r in results],
    marker="o",
    label="Measured speedup"
)

plt.plot(
    [r["threads"] for r in results],
    [r["ideal_speedup"] for r in results],
    linestyle="--",
    label="Ideal linear speedup"
)

plt.xlabel("CPU thread count")
plt.ylabel("Speedup")
plt.title("CPU Thread Scaling")
plt.xticks(thread_counts)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(PLOTS_DIR / "thread_speedup.png", dpi=150)
plt.close()

# Throughput plot
plt.figure(figsize=(9, 5))

plt.plot(
    [r["threads"] for r in results],
    [r["throughput_samples_sec"] for r in results],
    marker="o"
)

plt.xlabel("CPU thread count")
plt.ylabel("Throughput (samples/sec)")
plt.title("Throughput vs CPU Thread Count")
plt.xticks(thread_counts)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(PLOTS_DIR / "thread_throughput.png", dpi=150)
plt.close()

print("\nResults saved:", csv_path)
print("Plots saved in:", PLOTS_DIR)
print("========================================")
