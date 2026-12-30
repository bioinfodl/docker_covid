"""The comparison must reproduce the API's masks and count its failures as errors."""
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from ds_covid.mask_prediction import predict_masks

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "trainer" / "scripts"))

import compare_masks  # noqa: E402

CLASSES = {"COVID": 0, "Normal": 1}
SEG_PARAMS = {"clean_mask_components": 2, "clean_mask_closing_kernel": 15}


class _FakeUnet:
    """Answers the image itself: bright areas are lungs."""

    def predict(self, batch, verbose=0):
        return batch


def _image():
    image = np.random.default_rng(0).integers(0, 90, (299, 299)).astype("uint8")
    image[60:240, 40:130] = image[70:230, 165:260] = 220
    image[5:12, 5:12] = 220  # parasite island, removed by clean_mask
    return image


def test_masks_are_those_of_the_segmentation_service():
    path = REPO_ROOT / "segmentation-service/src/segmentation_service/model.py"
    spec = importlib.util.spec_from_file_location("seg_service_model", path)
    service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(service)
    service.model_loader = type("L", (), {"predict": staticmethod(lambda x: x[0])})()

    image = _image()
    png = service.predict_lung_mask(cv2.imencode(".png", image)[1].tobytes(), 256, 2, 15)
    expected = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    (mask,) = predict_masks(_FakeUnet(), [image], 256, SEG_PARAMS)

    assert mask.any() and not mask[5:12, 5:12].any()
    np.testing.assert_array_equal(mask, expected)


def test_empty_mask_is_a_failed_image():
    prep = {"clahe": False, "cropping": True, "denoising_method": None, "img_size": [32, 32]}
    image = _image()
    masks = [np.zeros_like(image), np.full_like(image, 255)]
    classifier = type("C", (), {"predict": lambda self, x, verbose: np.tile([0.1, 0.9], (len(x), 1))})()
    assert compare_masks.classify(classifier, [image, image], masks, prep).tolist() == [-1, 1]


def test_comparison_is_paired_and_failures_are_errors():
    truth = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    dataset = truth.copy()
    unet = np.array([-1, 1, 0, 1, 1, 1, 1, 0])
    result = compare_masks.compare(truth, dataset, unet, CLASSES)
    assert result["dataset_masks"]["accuracy"] == 1.0
    assert result["unet_masks"]["accuracy"] == 0.625
    assert result["accuracy_gap"] == 0.375
    assert result["unet_masks"]["failed_images"] == 1
    assert result["unet_masks"]["recall"] == pytest.approx({"COVID": 1 / 3, "Normal": 0.8})
    assert (result["correct_only_with_dataset_masks"], result["correct_only_with_unet_masks"]) == (3, 0)
    assert result["mcnemar_p_value"] == pytest.approx(0.25)


def test_recall_is_tested_class_by_class():
    """A loss on COVID must show even when gains on another class cancel it overall."""
    truth = np.repeat([0, 1], 10)
    dataset, unet = truth.copy(), truth.copy()
    unet[:6] = 1  # six COVID only recognised with the dataset masks
    dataset[10:16] = 0  # six Normal only recognised with the U-Net masks
    result = compare_masks.compare(truth, dataset, unet, CLASSES)
    assert (result["accuracy_gap"], result["mcnemar_p_value"]) == (0, 1)
    assert result["recall_tests"] == {
        "COVID": {
            "gap": pytest.approx(0.6), "correct_only_with_dataset_masks": 6,
            "correct_only_with_unet_masks": 0, "mcnemar_p_value": pytest.approx(2 / 2**6),
        },
        "Normal": {
            "gap": pytest.approx(-0.6), "correct_only_with_dataset_masks": 0,
            "correct_only_with_unet_masks": 6, "mcnemar_p_value": pytest.approx(2 / 2**6),
        },
    }
