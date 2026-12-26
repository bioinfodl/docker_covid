"""Lung masks predicted by the U-Net, computed as in segmentation-service."""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from ds_covid.normalization import to_unet_input
from ds_covid.segmentation import clean_mask

BATCH_SIZE = 32


def predict_masks(unet, images: list[np.ndarray], img_size: int, seg_params: dict) -> list[np.ndarray]:
    """Prédit les masks comme le fait segmentation-service (predict_lung_mask)."""
    resized = [cv2.resize(i, (img_size, img_size), interpolation=cv2.INTER_LINEAR) for i in images]
    predictions = unet.predict(to_unet_input(np.stack(resized)[..., None]), verbose=0)
    masks = []
    for image, prediction in zip(images, predictions, strict=True):
        mask = clean_mask(
            (prediction[:, :, 0] > 0.5).astype(np.uint8) * 255,
            n_components=seg_params["clean_mask_components"],
            closing_kernel_size=seg_params["clean_mask_closing_kernel"],
        )
        masks.append(cv2.resize(mask, image.shape[::-1], interpolation=cv2.INTER_NEAREST))
    return masks


def write_masks(
    model_path: Path, image_paths: Sequence[Path], mask_paths: Sequence[Path], img_size: int, seg_params: dict
) -> None:
    """Predict the mask of every image and write it to the matching path."""
    unet = tf.keras.models.load_model(model_path, compile=False)
    for start in range(0, len(image_paths), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in image_paths[batch]]
        masks = predict_masks(unet, images, img_size, seg_params)
        for path, mask in zip(mask_paths[batch], masks, strict=True):
            if not cv2.imwrite(str(path), mask):
                raise OSError(f"Écriture impossible : {path}")
