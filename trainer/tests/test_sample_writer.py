"""A failed image must disappear from the dataset, not become a labelled black image."""
import numpy as np
import pytest
from ds_covid.sample_writer import write_samples


def _loader(bad):
    def load(i):
        if i in bad:
            raise ValueError("unreadable")
        return np.full((2, 2, 1), i + 1), np.full((2, 2, 1), -(i + 1))
    return load


def _write(tmp_path, n, bad, ratio):
    paths = [tmp_path / "X.npy", tmp_path / "M.npy"]
    kept = write_samples([str(i) for i in range(n)], _loader(bad), paths, (2, 2, 1), "float32", ratio, "t")
    return kept, np.load(paths[0]), np.load(paths[1])


def test_failed_samples_are_dropped_and_arrays_stay_aligned(tmp_path):
    kept, x, m = _write(tmp_path, 600, {0, 300, 599}, 0.01)
    assert len(kept) == len(x) == len(m) == 597
    assert not {0, 300, 599} & set(kept)
    assert np.array_equal(x[:, 0, 0, 0], np.array(kept) + 1)
    assert np.array_equal(m, -x)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["M.npy", "X.npy"]


def test_no_failure_keeps_everything(tmp_path):
    kept, x, _ = _write(tmp_path, 5, set(), 0.0)
    assert kept == [0, 1, 2, 3, 4] and len(x) == 5


def test_too_many_failures_stop_the_stage(tmp_path):
    with pytest.raises(RuntimeError, match="2/10"):
        _write(tmp_path, 10, {1, 2}, 0.1)
