
from pathlib import Path
import sys

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "lab07" / "results" / "baseline_model.pth"


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 384),
            nn.ReLU(),
            nn.Linear(384, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = BaselineCNN(num_classes=10)

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


if __name__ == "__main__":
    model = load_model()

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    sample = torch.zeros(1, 1, 28, 28)

    with torch.no_grad():
        output = model(sample)

    print("Model loaded successfully.")
    print(f"Parameters: {parameters:,}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Model path: {MODEL_PATH}")
