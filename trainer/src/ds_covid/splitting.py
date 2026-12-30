"""Train/validation split that keeps every variant of an image on the same side."""

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

# augment.py names variants "<original stem>_aug<N>.png"
_VARIANT_SUFFIX = re.compile(r"_aug\d+$")


def sample_id(img_path: Path) -> str:
    """Return "<class>/<stem>" for .../<class>/images/<stem>.png."""
    return f"{img_path.parent.parent.name}/{img_path.stem}"


def source_id(identifier: str) -> str:
    """Return the id of the original image a sample comes from."""
    return _VARIANT_SUFFIX.sub("", identifier)


def split_by_source(
    ids: Sequence[str], val_split: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split sample indices by original image, stratified by class.

    Validation only holds originals, like the test set: scoring near-identical variants
    would add no information. Variants of validation images are left out of both sides.
    """
    ids = np.asarray(ids)
    sources = np.array([source_id(i) for i in ids])
    unique_sources = np.unique(sources)
    classes = [s.split("/", 1)[0] for s in unique_sources]
    _, val_sources = train_test_split(
        unique_sources, test_size=val_split, stratify=classes, random_state=seed
    )
    in_val = np.isin(sources, val_sources)
    return np.flatnonzero(~in_val), np.flatnonzero(in_val & (ids == sources))


def split_halves(ids: Sequence[str], seed: int) -> np.ndarray:
    """Return 1 or 2 for each sample: its half, stratified by class, variants together."""
    sources = np.array([source_id(i) for i in ids])
    unique_sources = np.unique(sources)
    classes = [s.split("/", 1)[0] for s in unique_sources]
    first, _ = train_test_split(unique_sources, test_size=0.5, stratify=classes, random_state=seed)
    return np.where(np.isin(sources, first), 1, 2)
