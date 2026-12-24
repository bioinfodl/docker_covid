"""Turns the uint8 arrays stored on disk into model inputs, at loading time.

Each formula must stay identical to the one its service applies at inference, any gap
being a train/serving skew:
- classifier: backend/app/features/preprocessing.py::preprocess_image
- U-Net: segmentation-service/src/segmentation_service/model.py::predict_lung_mask
"""

import numpy as np


def _require_uint8(array: np.ndarray) -> None:
    """Refuse arrays written before the uint8 storage: they are already normalised."""
    if array.dtype != np.uint8:
        raise TypeError(f"uint8 attendu, reçu {array.dtype} : relancer le stage de prétraitement")


def to_classifier_input(array: np.ndarray) -> np.ndarray:
    """Scale uint8 pixels to float32 in [-1, 1]."""
    _require_uint8(array)
    return (array.astype("float32") / 127.5) - 1.0


def to_unet_input(array: np.ndarray) -> np.ndarray:
    """Scale uint8 pixels to float32 in [0, 1]."""
    _require_uint8(array)
    return array.astype("float32") / 255.0


def to_mask_target(array: np.ndarray) -> np.ndarray:
    """Convert a {0, 1} uint8 mask to float32."""
    _require_uint8(array)
    return array.astype("float32")
