"""Stored uint8 + normalisation at loading must equal what the API feeds the model."""
import importlib.util
import sys
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from ds_covid.data import MemmapSequence
from ds_covid.normalization import to_classifier_input, to_mask_target, to_unet_input

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "trainer" / "scripts"))

import preprocess  # noqa: E402

PARAMS = {
    "img_size": [256, 256], "masking": True, "cropping": True, "clahe": True,
    "clahe_clip_limit": 2.0, "clahe_tile_grid_size": [8, 8], "denoising_method": None,
    "max_failed_ratio": 0.0,
}


def _load_backend_preprocessing():
    """Load the API's own file by path: a contract check, not a runtime dependency."""
    path = REPO_ROOT / "backend" / "app" / "features" / "preprocessing.py"
    spec = importlib.util.spec_from_file_location("backend_preprocessing", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # required by @dataclass
    spec.loader.exec_module(module)
    return module


def _write_pair(root: Path) -> tuple[Path, Path]:
    rows, cols = np.mgrid[0:299, 0:299]
    noise = np.random.default_rng(0).normal(0, 12, (299, 299))
    image = np.clip(120 + 70 * np.sin(cols / 9) + 40 * np.cos(rows / 13) + noise, 0, 255)
    mask = np.zeros((256, 256), "uint8")
    mask[40:210, 30:110] = mask[45:205, 140:225] = 255
    for sub, array in (("images", image.astype("uint8")), ("masks", mask)):
        (root / sub).mkdir()
        cv2.imwrite(str(root / sub / "a.png"), array)
    return root / "images" / "a.png", root / "masks" / "a.png"


def test_training_batch_is_bit_identical_to_api_input(tmp_path):
    image_path, mask_path = _write_pair(tmp_path)
    preprocess.write_split([image_path], [mask_path], [0], PARAMS, tmp_path / "X.npy", tmp_path / "y.npy", "t")
    stored = np.load(tmp_path / "X.npy", mmap_mode="r")
    batch, _ = MemmapSequence(
        stored, np.load(tmp_path / "y.npy"), 1, False, x_transform=to_classifier_input
    )[0]

    backend = _load_backend_preprocessing()
    segmentation = httpx.MockTransport(
        lambda _request: httpx.Response(200, content=mask_path.read_bytes())
    )
    with httpx.Client(transport=segmentation) as client:
        served = backend.preprocess_image(
            image_path.read_bytes(),
            backend.PreprocessOptions(
                segmentation_service_url="http://seg", segmentation_client=client
            ),
        )

    assert stored.dtype == np.uint8
    assert batch.dtype == served.dtype == np.float32
    np.testing.assert_array_equal(batch, served)


def test_unet_input_and_mask_ranges():
    pixels = np.array([0, 1, 255], "uint8")
    np.testing.assert_array_equal(to_unet_input(pixels), pixels.astype("float32") / 255.0)
    assert to_mask_target(np.array([0, 1], "uint8")).tolist() == [0.0, 1.0]


@pytest.mark.parametrize("transform", [to_classifier_input, to_unet_input, to_mask_target])
def test_already_normalised_arrays_are_refused(transform):
    with pytest.raises(TypeError, match="uint8"):
        transform(np.zeros(3, "float32"))
