
import sys
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab10" / "src"))

from model import load_model


def test_model_regression_accuracy():
    model = load_model()
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    dataset = datasets.FashionMNIST(
        root=ROOT / "data",
        train=False,
        download=True,
        transform=transform
    )

    # Fixed subset of 1000 test images
    subset = Subset(dataset, range(1000))
    loader = DataLoader(
        subset,
        batch_size=64,
        shuffle=False
    )

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total

    print(f"\nRegression accuracy: {accuracy * 100:.2f}%")

    assert accuracy >= 0.6341
