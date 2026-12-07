
import sys
import yaml
import csv
import time
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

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

model.load_state_dict(
    torch.load(model_path, map_location=device, weights_only=True)
)

model.eval()

# Test dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

test_dataset = datasets.FashionMNIST(
    root=ROOT / config["data"]["root"],
    train=False,
    download=True,
    transform=transform
)

batch_sizes = config["benchmark"]["batch_sizes"]
warmup = config["benchmark"]["warmup_iterations"]

results = []

print("\n========== THROUGHPUT BENCHMARK ==========")

for batch_size in batch_sizes:

    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Warm-up
    warmup_x = torch.randn(batch_size, 1, 28, 28)

    with torch.inference_mode():
        for _ in range(warmup):
            model(warmup_x)

    total_samples = 0

    start = time.perf_counter()

    with torch.inference_mode():
        for images, labels in loader:
            model(images)
            total_samples += images.size(0)

    elapsed = time.perf_counter() - start

    throughput = total_samples / elapsed
    latency_per_batch_ms = elapsed / len(loader) * 1000
    latency_per_sample_ms = elapsed / total_samples * 1000

    results.append({
        "batch_size": batch_size,
        "total_samples": total_samples,
        "total_time_sec": elapsed,
        "throughput_samples_sec": throughput,
        "latency_per_batch_ms": latency_per_batch_ms,
        "latency_per_sample_ms": latency_per_sample_ms
    })

    print(
        f"Batch {batch_size:3d} | "
        f"Throughput: {throughput:10.2f} samples/sec | "
        f"Time: {elapsed:.3f}s"
    )

# Save CSV
csv_path = RESULTS_DIR / "throughput_results.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Plot throughput
plt.figure(figsize=(9, 5))

plt.plot(
    [r["batch_size"] for r in results],
    [r["throughput_samples_sec"] for r in results],
    marker="o"
)

plt.xlabel("Batch size")
plt.ylabel("Throughput (samples/sec)")
plt.title("CNN Throughput vs Batch Size")
plt.xticks(batch_sizes)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(PLOTS_DIR / "throughput_vs_batch_size.png", dpi=150)
plt.close()

# Plot latency per sample
plt.figure(figsize=(9, 5))

plt.plot(
    [r["batch_size"] for r in results],
    [r["latency_per_sample_ms"] for r in results],
    marker="o"
)

plt.xlabel("Batch size")
plt.ylabel("Average latency per sample (ms)")
plt.title("Average Per-Sample Latency vs Batch Size")
plt.xticks(batch_sizes)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(PLOTS_DIR / "latency_per_sample_vs_batch_size.png", dpi=150)
plt.close()

print("\nResults saved:", csv_path)
print("Plots saved in:", PLOTS_DIR)
print("==========================================")
