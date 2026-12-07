
import yaml
import csv
import time
import torch
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "lab09" / "configs" / "config.yaml"
RESULTS_DIR = ROOT / "lab09" / "results"
PLOTS_DIR = ROOT / "lab09" / "plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

torch.manual_seed(config["project"]["seed"])

device = torch.device("cpu")
torch.set_num_threads(torch.get_num_threads())

matrix_sizes = config["roofline"]["matrix_sizes"]
elementwise_size = config["roofline"]["elementwise_size"]

results = []

print("\n========== ROOFLINE EXPERIMENT ==========")
print("CPU threads:", torch.get_num_threads())

# Matrix multiplication
for n in matrix_sizes:
    print(f"\nMatrix multiplication: {n} x {n}")

    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)

    # Warm-up
    torch.mm(a, b)

    repetitions = 5
    start = time.perf_counter()

    for _ in range(repetitions):
        torch.mm(a, b)

    elapsed = (time.perf_counter() - start) / repetitions

    flops = 2 * (n ** 3)
    gflops = flops / elapsed / 1e9

    # Approximate arithmetic intensity:
    # 2*n^3 FLOPs / (3*n^2*4 bytes)
    arithmetic_intensity = n / 6

    results.append({
        "workload": "matrix_multiplication",
        "size": n,
        "time_sec": elapsed,
        "gflops": gflops,
        "bandwidth_gb_sec": "",
        "arithmetic_intensity": arithmetic_intensity
    })

    print(f"Time: {elapsed:.4f} sec")
    print(f"Performance: {gflops:.4f} GFLOP/s")

    del a, b

# Element-wise addition
print("\nElement-wise addition")

n = elementwise_size

a = torch.randn(n, dtype=torch.float32)
b = torch.randn(n, dtype=torch.float32)

# Warm-up
c = a + b

repetitions = 10

start = time.perf_counter()

for _ in range(repetitions):
    c = a + b

elapsed = (time.perf_counter() - start) / repetitions

# Read A and B, write C: 3 * 4 bytes per element
bytes_transferred = 3 * 4 * n
bandwidth = bytes_transferred / elapsed / 1e9

arithmetic_intensity = 1 / 12

results.append({
    "workload": "elementwise_addition",
    "size": n,
    "time_sec": elapsed,
    "gflops": "",
    "bandwidth_gb_sec": bandwidth,
    "arithmetic_intensity": arithmetic_intensity
})

print(f"Elements: {n:,}")
print(f"Time: {elapsed:.4f} sec")
print(f"Memory bandwidth: {bandwidth:.4f} GB/s")

# Save results
csv_path = RESULTS_DIR / "roofline_results.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Matrix performance plot
matrix_results = [
    r for r in results
    if r["workload"] == "matrix_multiplication"
]

plt.figure(figsize=(9, 5))

plt.plot(
    [r["size"] for r in matrix_results],
    [r["gflops"] for r in matrix_results],
    marker="o"
)

plt.xlabel("Matrix size")
plt.ylabel("Performance (GFLOP/s)")
plt.title("Matrix Multiplication Performance")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(PLOTS_DIR / "roofline_compute.png", dpi=150)
plt.close()

# Arithmetic intensity plot
plt.figure(figsize=(9, 5))

plt.bar(
    ["Matrix multiplication", "Element-wise addition"],
    [
        matrix_results[-1]["arithmetic_intensity"],
        arithmetic_intensity
    ]
)

plt.ylabel("Arithmetic intensity (FLOP/byte)")
plt.title("Arithmetic Intensity Comparison")
plt.tight_layout()

plt.savefig(PLOTS_DIR / "arithmetic_intensity.png", dpi=150)
plt.close()

print("\nResults saved:", csv_path)
print("Plots saved in:", PLOTS_DIR)
print("=========================================")
