"""No training mask may come from a U-Net that learnt the image."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from ds_covid.splitting import sample_id, split_halves

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import predict_masks as script  # noqa: E402

CLASSES = {"COVID": 0, "Normal": 1}


@pytest.fixture
def predictions(monkeypatch, tmp_path):
    """Fake dataset and U-Nets. Returns {model name: ids of the images it was given}."""
    used = {}

    def fake_write_masks(model, images, masks, *_):
        used[model.name] = {sample_id(p) for p in images}
        for mask in masks:
            cv2.imwrite(str(mask), np.zeros((4, 4), "uint8"))

    monkeypatch.setattr(script, "write_masks", fake_write_masks)
    monkeypatch.setattr(script.tf.config.experimental, "enable_op_determinism", lambda: None)
    for name in ("AUGMENTED_DIR", "MODELS_DIR", "PREDICTED_MASKS_DIR", "SEGMENTATION_DIR"):
        monkeypatch.setattr(script, name, tmp_path / name)
    monkeypatch.setattr(script, "PARAMS_FILE", tmp_path / "params.yaml")
    for split, count in (("train", 10), ("test", 2)):
        for name in CLASSES:
            folder = tmp_path / "AUGMENTED_DIR" / split / name / "images"
            folder.mkdir(parents=True)
            for i in range(count):
                cv2.imwrite(str(folder / f"{split}-{i}.png"), np.zeros((4, 4), "uint8"))
    # COVID/train-0 was dropped before the training of the U-Nets
    learnt = [f"{name}/train-{i}" for name in CLASSES for i in range(10)][1:]
    (tmp_path / "SEGMENTATION_DIR").mkdir()
    np.save(tmp_path / "SEGMENTATION_DIR/ids_train.npy", np.array(learnt))
    return used


def _run(source: str) -> None:
    script.PARAMS_FILE.write_text(yaml.safe_dump({
        "preprocess": {"classes": CLASSES, "img_size": [4, 4], "random_seed": 42, "train_masks": source},
        "segmentation": {},
    }), encoding="utf-8")
    script.main()


def test_each_unet_only_draws_images_it_has_not_learnt(predictions):
    _run("unet")
    learnt = np.load(script.SEGMENTATION_DIR / "ids_train.npy")
    halves = split_halves(learnt, 42)
    for half in (1, 2):
        assert not predictions[f"mask_unet_{half}.keras"] & set(learnt[halves == half])
    drawn = predictions["mask_unet_1.keras"] | predictions["mask_unet_2.keras"]
    assert len(drawn) == 20 and "COVID/train-0" in drawn
    assert all(i.split("/")[1].startswith("test") for i in predictions["segmentation.keras"])
    assert len(list(script.PREDICTED_MASKS_DIR.rglob("*.png"))) == 24


def test_dataset_training_masks_only_need_the_test_masks(predictions):
    _run("unet")
    predictions.clear()
    _run("dataset")
    assert list(predictions) == ["segmentation.keras"]
    assert not (script.PREDICTED_MASKS_DIR / "train").exists()
