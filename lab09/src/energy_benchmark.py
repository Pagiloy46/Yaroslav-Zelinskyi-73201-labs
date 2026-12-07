
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from codecarbon import EmissionsTracker

import sys

# ==========================================
# PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "lab09" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.append(str(ROOT / "lab07" / "src"))
from models import BaselineCNN

SEED = 42
BATCH_SIZE = 128
NUM_THREADS = 12

torch.manual_seed(SEED)
torch.set_num_threads(NUM_THREADS)

device = torch.device("cpu")

# ==========================================
# DATASETS
# ==========================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

train_dataset = datasets.FashionMNIST(
    root=ROOT / "data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root=ROOT / "data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# MODEL
# ==========================================

model = BaselineCNN(num_classes=10).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ==========================================
# 1. TRAINING ENERGY MEASUREMENT
# ==========================================

print("\n========== TRAINING ENERGY ==========")

training_tracker = EmissionsTracker(
    project_name="Lab09_Training",
    output_dir=str(RESULTS_DIR),
    output_file="training_emissions.csv",
    log_level="error"
)

training_tracker.start()

model.train()
total_loss = 0

for images, labels in train_loader:
    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()

    outputs = model(images)
    loss = criterion(outputs, labels)

    loss.backward()
    optimizer.step()

    total_loss += loss.item()

training_emissions = training_tracker.stop()

average_loss = total_loss / len(train_loader)

print("Training completed.")
print(f"Average loss: {average_loss:.4f}")
print(f"Training emissions: {training_emissions:.8f} kg CO2eq")

# ==========================================
# 2. INFERENCE ENERGY MEASUREMENT
# ==========================================

print("\n========== INFERENCE ENERGY ==========")

model.eval()

inference_tracker = EmissionsTracker(
    project_name="Lab09_Inference",
    output_dir=str(RESULTS_DIR),
    output_file="inference_emissions.csv",
    log_level="error"
)

inference_tracker.start()

correct = 0
total = 0

with torch.inference_mode():
    for images, labels in test_loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

inference_emissions = inference_tracker.stop()

accuracy = 100 * correct / total

print("Inference completed.")
print(f"Test accuracy: {accuracy:.2f}%")
print(f"Inference emissions: {inference_emissions:.8f} kg CO2eq")

# ==========================================
# SUMMARY
# ==========================================

print("\n========== ENERGY SUMMARY ==========")
print(f"Training emissions:  {training_emissions:.8f} kg CO2eq")
print(f"Inference emissions: {inference_emissions:.8f} kg CO2eq")
print("Training: one full epoch on Fashion-MNIST.")
print("Inference: one full pass over the test dataset.")
print("Detailed energy data saved in results directory.")
print("====================================")
