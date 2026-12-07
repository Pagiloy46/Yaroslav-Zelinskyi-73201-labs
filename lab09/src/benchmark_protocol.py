
import sys
import yaml
import json
import torch
import onnxruntime as ort

from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "lab09" / "configs" / "config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

pytorch_path = ROOT / config["models"]["pytorch_checkpoint"]
onnx_path = ROOT / config["models"]["onnx_model"]

results_dir = ROOT / "lab09" / "results"
results_dir.mkdir(parents=True, exist_ok=True)

# Check model availability
print("========== MODEL CHECK ==========")

print("PyTorch model:", pytorch_path)
print("Exists:", pytorch_path.exists())

print("ONNX model:", onnx_path)
print("Exists:", onnx_path.exists())

if not pytorch_path.exists():
    raise FileNotFoundError(f"PyTorch checkpoint not found: {pytorch_path}")

if not onnx_path.exists():
    raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

# CPU information
cpu_threads = torch.get_num_threads()

protocol = {
    "experiment": config["project"]["name"],
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "seed": config["project"]["seed"],
    "device": config["project"]["device"],
    "workload": "Single-sample Fashion-MNIST CNN inference",
    "input_shape": [1, 1, 28, 28],
    "warmup_iterations": config["benchmark"]["warmup_iterations"],
    "measurement_repetitions": config["benchmark"]["repetitions"],
    "batch_sizes": config["benchmark"]["batch_sizes"],
    "thread_counts": config["benchmark"]["thread_counts"],
    "latency_metrics": ["p50", "p95", "p99"],
    "cpu_threads_default": cpu_threads,
    "pytorch_version": torch.__version__,
    "onnxruntime_version": ort.__version__,
    "pytorch_checkpoint": str(pytorch_path.relative_to(ROOT)),
    "onnx_model": str(onnx_path.relative_to(ROOT)),
    "controlled_conditions": [
        "CPU execution",
        "Laptop connected to power",
        "Unnecessary applications closed",
        "Same input shape for all tests",
        "Same model weights",
        "10 warm-up iterations",
        "100 measurement repetitions"
    ],
    "limitations": [
        "CPU frequency and thermal conditions may affect measurements",
        "Background processes may introduce variability",
        "Energy and carbon values are estimates"
    ]
}

output_path = results_dir / "benchmark_protocol.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(protocol, file, indent=4)

print("\n========== BENCHMARK PROTOCOL ==========")
print(json.dumps(protocol, indent=4))
print("\nProtocol saved to:", output_path)
print("========================================")
