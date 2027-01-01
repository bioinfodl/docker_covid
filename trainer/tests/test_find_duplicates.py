"""Copies of an X-ray: report them, and keep a single one for training."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from ds_covid.duplicates import select_copies

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import augment  # noqa: E402
import find_duplicates  # noqa: E402


def make_xray(seed: int) -> np.ndarray:
    """Return a textured image: the same overall shape for all, different details."""
    noise = np.random.default_rng(seed).normal(size=(256, 256)).astype("float32")
    texture = cv2.GaussianBlur(noise, (0, 0), 4)
    shape = np.zeros((256, 256), "float32")
    cv2.ellipse(shape, (128, 128), (90, 110), 0, 0, 360, 80, -1)
    return np.clip(70 + shape + 15 * texture / texture.std(), 0, 255).astype("uint8")


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """Ten different images, plus three copies of two of them."""
    monkeypatch.setattr(find_duplicates, "AUGMENTED_DIR", tmp_path / "augmented")
    monkeypatch.setattr(find_duplicates, "REPORT_DIR", tmp_path / "duplicates")

    def add(split, name, image):
        folder = tmp_path / "augmented" / split / name.split("/")[0] / "images"
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / f"{name.split('/')[1]}.png"), image)

    for i in range(8):
        add("train", f"Normal/Normal-{i}", make_xray(i))
    add("test", "COVID/COVID-1", make_xray(20))
    add("test", "COVID/COVID-2", make_xray(21))
    add("test", "Normal/Normal-90", make_xray(0))  # same pixels
    paler = np.roll(make_xray(1), (5, -4), axis=(0, 1)) * 0.7 + 50
    add("test", "Normal/Normal-91", paler.astype("uint8"))  # paler and shifted
    add("train", "COVID/COVID-3", make_xray(20))  # same pixels
    add("train", "COVID/COVID-3_aug0", make_xray(21))  # a variant, to be ignored
    return tmp_path / "duplicates"


def test_copies_are_found_and_other_images_are_not(dataset):
    find_duplicates.main()
    report = json.loads((dataset / "report.json").read_text())
    assert (report["images"], report["test_images"]) == (13, 4)
    assert report["identical_pixels"]["test_images_with_a_copy_in_train"] == 2
    for threshold in ("0.6", "0.7", "0.8", "0.9"):
        found = report["similar_details"][threshold]
        assert found["pairs"] == found["pairs_across_split"] == 3
        assert found["test_images_with_a_copy_in_train_per_class"] == {"COVID": 1, "Normal": 2}
    with open(dataset / "pairs.csv", newline="", encoding="utf-8") as f:
        copies = [row for row in csv.DictReader(f) if float(row["score"]) > 0.9]
    assert {(row["image_1"], row["image_2"]) for row in copies} == {
        ("Normal/Normal-90", "Normal/Normal-0"), ("Normal/Normal-91", "Normal/Normal-1"),
        ("COVID/COVID-1", "COVID/COVID-3"),
    }


def test_copies_with_another_class_are_counted():
    report = find_duplicates.summarize(
        [(0, 1, 0.9), (1, 2, 0.9)], ["COVID/a", "Normal/b", "Normal/c"], ["train", "test", "test"]
    )
    assert report["pairs_with_different_classes"] == 1
    assert report["pairs_across_split"] == 1
    assert report["pairs"] == 2


def test_missing_dataset_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(find_duplicates, "AUGMENTED_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="augment.py"):
        find_duplicates.main()


def test_one_copy_is_kept_for_training_and_none_if_the_test_has_one():
    # 0-1-2 are copies, all in training | 3-4 too, but 4 is in the test | 5-6 both in the test
    is_test = [False, False, False, False, True, True, True, False]
    pairs = [(1, 2, 0.95), (0, 2, 1.0), (3, 4, 0.9), (5, 6, 1.0)]
    assert select_copies(pairs, is_test) == [1, 2, 3]


def test_augment_leaves_training_copies_out(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "COVID" / "images"
    raw.mkdir(parents=True)
    for i in range(20):  # each X-ray is there twice
        cv2.imwrite(str(raw / f"COVID-{i}.png"), make_xray(i % 10))
    monkeypatch.setattr(augment, "RAW_DIR", tmp_path / "raw")
    params = {
        "classes": {"COVID": 0}, "max_samples_per_class": None, "test_split": 0.2, "random_seed": 0,
    }
    before = augment.split_dataset(params)
    after, removed = augment.remove_copies(before, 0.9)
    train, test = after["COVID"]
    assert test == before["COVID"][1]
    assert sorted([*train, *removed]) == sorted(before["COVID"][0])
    pixels = [cv2.imread(str(f)).tobytes() for f in train]
    assert len(set(pixels)) == len(pixels)
    assert not set(pixels) & {cv2.imread(str(f)).tobytes() for f in test}
    assert augment.remove_copies(before, None) == (before, [])
