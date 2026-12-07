
import torch
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab10" / "src"))

from preprocessing import preprocess_image


def test_preprocess_image_shape():
    image = torch.zeros((28, 28)).tolist()
    result = preprocess_image(image)

    assert result.shape == (1, 1, 28, 28)


def test_preprocess_image_dtype():
    image = torch.zeros((28, 28)).tolist()
    result = preprocess_image(image)

    assert result.dtype == torch.float32


def test_preprocess_image_finite():
    image = torch.zeros((28, 28)).tolist()
    result = preprocess_image(image)

    assert torch.isfinite(result).all()


def test_preprocess_rejects_wrong_shape():
    image = torch.zeros((28, 27)).tolist()

    with pytest.raises(ValueError):
        preprocess_image(image)
