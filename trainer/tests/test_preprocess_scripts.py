"""Both preprocessing scripts must drop a failing image together with its label/mask."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import preprocess  # noqa: E402
import preprocess_segmentation  # noqa: E402

PARAMS = {"img_size": [32, 32], "masking": True, "cropping": True, "max_failed_ratio": 0.5}


def _make_images(root: Path) -> tuple[list[Path], list[Path]]:
    """Three pairs; the mask of `b` is empty (no lung pixel to crop to)."""
    rng = np.random.default_rng(0)
    for sub in ("images", "masks"):
        (root / sub).mkdir()
    for name in "abc":
        mask = np.zeros((64, 64), "uint8")
        if name != "b":
            mask[10:50, 10:50] = 255
        cv2.imwrite(str(root / "images" / f"{name}.png"), rng.integers(1, 255, (64, 64), "uint8"))
        cv2.imwrite(str(root / "masks" / f"{name}.png"), mask)
    images = sorted((root / "images").glob("*.png"))
    return images, [root / "masks" / p.name for p in images]


def test_classification_drops_failed_image_and_its_label(tmp_path):
    images, masks = _make_images(tmp_path)
    kept = preprocess.write_split(
        images, masks, [0, 1, 2], PARAMS, tmp_path / "X.npy", tmp_path / "y.npy", "t"
    )
    x = np.load(tmp_path / "X.npy")
    assert kept == [0, 2]
    assert np.load(tmp_path / "y.npy").tolist() == [0, 2]
    assert len(x) == 2 and all(row.any() for row in x)


def test_segmentation_drops_unreadable_pair(tmp_path):
    images, masks = _make_images(tmp_path)
    images[2].write_bytes(b"broken")
    kept = preprocess_segmentation.write_split(
        images, masks, PARAMS, tmp_path / "X.npy", tmp_path / "M.npy", "t"
    )
    assert kept == [0, 1]
    assert len(np.load(tmp_path / "X.npy")) == len(np.load(tmp_path / "M.npy")) == 2


def test_masks_come_from_the_requested_source(monkeypatch, tmp_path):
    monkeypatch.setattr(preprocess, "PREDICTED_MASKS_DIR", tmp_path / "predicted")
    image = tmp_path / "train/COVID/images/a.png"
    assert preprocess.list_masks([image], "train", "dataset") == [tmp_path / "train/COVID/masks/a.png"]
    assert preprocess.list_masks([image], "train", "unet") == [tmp_path / "predicted/train/COVID/a.png"]
    with pytest.raises(ValueError, match="inconnue"):
        preprocess.list_masks([image], "train", "Unet")
