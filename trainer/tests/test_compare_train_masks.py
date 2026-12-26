"""The mask experiment must never use a mask drawn by a U-Net that learnt the image."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import compare_train_masks as script  # noqa: E402

CLASSES = {"COVID": 0, "Normal": 1}
IDS = [f"{name}/{name}-{i}{suffix}" for name in CLASSES for i in range(10) for suffix in ("", "_aug1")]


@pytest.fixture
def folders(monkeypatch, tmp_path):
    """Move every folder of the script to a temporary one."""
    for name, path in {
        "WORK_DIR": "work", "RUNS_DIR": "out/runs", "PROCESSED_DIR": "processed",
        "AUGMENTED_DIR": "augmented", "MODELS_DIR": "models",
    }.items():
        monkeypatch.setattr(script, name, tmp_path / path)
    return tmp_path


def _write_processed(folder: Path, ids: list[str], fill: int) -> None:
    folder.mkdir(parents=True)
    np.save(folder / "ids_train.npy", np.array(ids))
    np.save(folder / "y_train.npy", np.arange(len(ids)))
    np.save(folder / "X_train.npy", np.full((len(ids), 4, 4, 1), fill, "uint8"))


def test_halves_share_no_image_and_keep_variants_together():
    first, second = script.split_halves(IDS, seed=42)
    assert first | second == set(IDS)
    assert not {script.source_id(i) for i in first} & {script.source_id(i) for i in second}
    for half in (first, second):
        assert sum(i.startswith("COVID/") for i in half) == 10
    assert script.split_halves(IDS, seed=42) == (first, second)


def test_each_half_gets_the_masks_of_the_other_unet(monkeypatch, folders):
    for split, ids in {"train": IDS, "test": ["COVID/t", "Normal/t"]}.items():
        for identifier in ids:
            name, stem = identifier.split("/")
            path = folders / "augmented" / split / name / "images" / f"{stem}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), np.zeros((4, 4), "uint8"))
    used = {}

    class InlinePool:
        """Records the calls instead of starting a process."""

        def __init__(self, *_, **__): ...
        def __enter__(self): return self
        def __exit__(self, *_): ...

        def submit(self, _, model, images, masks, *__):
            used[model] = {script.sample_id(p) for p in images}
            assert all(m.parent.is_dir() and not m.is_relative_to(folders / "augmented") for m in masks)
            return type("Future", (), {"result": lambda self: None})()

    monkeypatch.setattr(script, "ProcessPoolExecutor", InlinePool)
    first, second = script.split_halves(IDS, seed=42)
    script.predict_all_masks((first, second), {
        "preprocess": {"classes": CLASSES, "img_size": [4, 4]}, "segmentation": {},
    })
    assert used == {
        folders / "out/runs/unet-1/segmentation.keras": second,
        folders / "out/runs/unet-2/segmentation.keras": first,
        folders / "models/segmentation.keras": {"COVID/t", "Normal/t"},
    }


def test_both_sources_keep_the_same_images(folders):
    _write_processed(folders / "processed", ["a", "b", "c"], fill=1)
    _write_processed(folders / "work/unet_masks/processed", ["a", "c"], fill=2)
    assert script.align_sources() == 1
    for source, fill in (("dataset", 1), ("unet", 2)):
        processed = folders / "work" / source / "processed"
        assert np.load(processed / "ids_train.npy").tolist() == ["a", "c"]
        assert (np.load(processed / "X_train.npy") == fill).all()
    assert np.load(folders / "work/dataset/processed/y_train.npy").tolist() == [0, 2]


def test_validation_uses_the_unet_masks_and_the_images_kept_from_training(folders):
    _write_processed(folders / "work/unet/processed", IDS, fill=2)
    script.write_validation(43, 0.2)
    _, expected = script.split_by_source(IDS, 0.2, 43)
    assert np.load(folders / "work/val-43/y_test.npy").tolist() == expected.tolist()
    assert (np.load(folders / "work/val-43/X_test.npy") == 2).all()


def _scores(recall: float, accuracy: float) -> dict:
    return {split: {"covid_recall": recall, "accuracy": accuracy} for split in ("val", "test")}


@pytest.mark.parametrize(("recalls", "accuracy", "adopted"), [
    ((0.92, 0.93), 0.895, True),    # better recall, small loss of accuracy
    ((0.92, 0.89), 0.900, False),   # one seed does worse
    ((0.92, 0.90), 0.900, False),   # one seed does no better
    ((0.92, 0.93), 0.880, False),   # too much accuracy lost
])
def test_the_rule_needs_every_seed_and_a_stable_accuracy(recalls, accuracy, adopted):
    result = script.summarize({
        seed: {"dataset": _scores(0.90, 0.90), "unet": _scores(recall, accuracy)}
        for seed, recall in enumerate(recalls)
    })
    assert result["adopt_unet_masks"] is adopted


def test_a_run_with_other_parameters_is_not_reused(tmp_path):
    result = tmp_path / "scores.json"
    assert not script.is_done(result, {"a": 1})
    result.write_text("{}", encoding="utf-8")
    (tmp_path / "params.yaml").write_text("a: 1", encoding="utf-8")
    assert script.is_done(result, {"a": 1})
    assert not script.is_done(result, {"a": 2})
