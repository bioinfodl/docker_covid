"""No original image may contribute to both sides of the train/validation split."""
from pathlib import Path

import numpy as np
from ds_covid.splitting import sample_id, source_id, split_by_source, split_halves

VARIANTS = ("", "_aug0", "_aug1", "_aug10")


def _ids(n_covid=40, n_normal=120):
    names = [f"COVID/COVID-{i}" for i in range(n_covid)]
    names += [f"Normal/Normal-{i}" for i in range(n_normal)]
    return np.array([n + v for n in names for v in VARIANTS])


def test_ids_include_class_and_strip_only_the_variant_suffix():
    path = Path("data/augmented/train/Viral Pneumonia/images/Viral Pneumonia-7_aug2.png")
    assert sample_id(path) == "Viral Pneumonia/Viral Pneumonia-7_aug2"
    assert source_id(sample_id(path)) == "Viral Pneumonia/Viral Pneumonia-7"
    assert source_id("COVID/a_august") == "COVID/a_august"


def test_no_source_on_both_sides():
    ids = _ids()
    train, val = split_by_source(ids, 0.15, 42)
    assert not {source_id(i) for i in ids[train]} & {source_id(i) for i in ids[val]}


def test_validation_is_originals_only_and_stratified():
    ids = _ids()
    train, val = split_by_source(ids, 0.15, 42)
    assert all("_aug" not in i for i in ids[val])
    assert len(val) == 24 and sum(i.startswith("COVID") for i in ids[val]) == 6
    assert len(train) == (160 - 24) * len(VARIANTS)


def test_split_is_reproducible():
    first, second = (split_by_source(_ids(), 0.15, 42) for _ in range(2))
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_halves_keep_variants_together_and_share_each_class():
    ids = _ids()
    halves = split_halves(ids, 42)
    first, second = ({source_id(i) for i in ids[halves == n]} for n in (1, 2))
    assert not first & second and len(first | second) == 160
    assert sum(i.startswith("COVID/") for i in first) == 20 and len(first) == 80
    assert np.array_equal(halves, split_halves(ids, 42))
