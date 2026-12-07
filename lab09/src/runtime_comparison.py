
import sys
import csv
import time
import numpy as np
import torch
import onnxruntime as ort

from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "lab09" / "results"
PLOTS_DIR = ROOT / "lab09" / "plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.append(str(ROOT / "lab07" / "src"))
from models import BaselineCNN

# Benchmark settings
SEED = 42
WARMUP = 10
REPETITIONS = 100
BATCH_SIZE = 1

torch.manual_seed(SEED)
torch.set_num_threads(1)

device = torch.device("cpu")

PYTORCH_PATH = ROOT / "lab07" / "results" / "baseline_model.pth"
ONNX_PATH = ROOT / "lab08" / "results" / "baseline_model.onnx"

if not PYTORCH_PATH.exists():
    raise FileNotFoundError(f"PyTorch model not found: {PYTORCH_PATH}")

if not ONNX_PATH.exists():
    raise FileNotFoundError(f"ONNX model not found: {ONNX_PATH}")

# ==========================================
# LOAD PYTORCH MODEL
# ==========================================

pytorch_model = BaselineCNN(num_classes=10)

pytorch_model.load_state_dict(
    torch.load(PYTORCH_PATH, map_location=device, weights_only=True)
)

pytorch_model.eval()

# ==========================================
# LOAD ONNX MODEL
# ==========================================

session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 1
session_options.inter_op_num_threads = 1

onnx_session = ort.InferenceSession(
    str(ONNX_PATH),
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

input_name = onnx_session.get_inputs()[0].name

# ==========================================
# INPUT
# ==========================================

input_tensor = torch.randn(BATCH_SIZE, 1, 28, 28)
input_numpy = input_tensor.numpy()

# ==========================================
# NUMERICAL VALIDATION
# ==========================================

with torch.inference_mode():
    pytorch_output = pytorch_model(input_tensor).numpy()

onnx_output = onnx_session.run(
    None,
    {input_name: input_numpy}
)[0]

max_error = float(np.max(np.abs(pytorch_output - onnx_output)))

print("\n========== NUMERICAL VALIDATION ==========")
print(f"Maximum absolute error: {max_error:.8f}")
print(f"Tolerance: 0.0001")
print(f"Outputs match: {max_error <= 1e-4}")

# ==========================================
# PYTORCH BENCHMARK
# ==========================================

pytorch_times = []

with torch.inference_mode():
    for _ in range(WARMUP):
        pytorch_model(input_tensor)

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        pytorch_model(input_tensor)
        pytorch_times.append((time.perf_counter() - start) * 1000)

# ==========================================
# ONNX BENCHMARK
# ==========================================

onnx_times = []

for _ in range(WARMUP):
    onnx_session.run(None, {input_name: input_numpy})

for _ in range(REPETITIONS):
    start = time.perf_counter()
    onnx_session.run(None, {input_name: input_numpy})
    onnx_times.append((time.perf_counter() - start) * 1000)

# ==========================================
# RESULTS
# ==========================================

pytorch_p50 = median(pytorch_times)
onnx_p50 = median(onnx_times)

pytorch_p95 = float(np.percentile(pytorch_times, 95))
onnx_p95 = float(np.percentile(onnx_times, 95))

pytorch_p99 = float(np.percentile(pytorch_times, 99))
onnx_p99 = float(np.percentile(onnx_times, 99))

speedup = pytorch_p50 / onnx_p50

pytorch_size = PYTORCH_PATH.stat().st_size / (1024 * 1024)
onnx_size = ONNX_PATH.stat().st_size / (1024 * 1024)

results = [
    {
        "runtime": "PyTorch",
        "p50_ms": pytorch_p50,
        "p95_ms": pytorch_p95,
        "p99_ms": pytorch_p99,
        "model_size_mb": pytorch_size
    },
    {
        "runtime": "ONNX Runtime",
        "p50_ms": onnx_p50,
        "p95_ms": onnx_p95,
        "p99_ms": onnx_p99,
        "model_size_mb": onnx_size
    }
]

print("\n========== RUNTIME COMPARISON ==========")

for result in results:
    print(
        f"{result['runtime']}: "
        f"p50={result['p50_ms']:.4f} ms | "
        f"p95={result['p95_ms']:.4f} ms | "
        f"p99={result['p99_ms']:.4f} ms | "
        f"Size={result['model_size_mb']:.3f} MB"
    )

print(f"\nONNX speedup: {speedup:.3f}x")
print(f"Maximum numerical error: {max_error:.8f}")

# ==========================================
# SAVE CSV
# ==========================================

csv_path = RESULTS_DIR / "runtime_comparison.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nResults saved:", csv_path)
print("=========================================")
