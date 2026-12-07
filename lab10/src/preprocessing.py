
import torch
import numpy as np


IMAGE_SIZE = 28
MEAN = 0.2860
STD = 0.3530


def preprocess_image(image):
    """
    Convert a 28x28 grayscale image with pixel values in [0, 1]
    into a normalized float32 tensor with shape [1, 1, 28, 28].
    """

    image = np.asarray(image, dtype=np.float32)

    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Expected image shape (28, 28), got {image.shape}"
        )

    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinite values")

    if image.min() < 0.0 or image.max() > 1.0:
        raise ValueError("Pixel values must be in range [0, 1]")

    tensor = torch.from_numpy(image)
    tensor = (tensor - MEAN) / STD
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    return tensor.to(dtype=torch.float32)
