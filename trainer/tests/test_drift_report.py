"""The drift reference must represent every class, reproducibly."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import drift_report  # noqa: E402


def _dataset(originals_per_class):
    """Class-sorted rows holding their own index, each original followed by one variant."""
    ids = np.array([
        f"C{label}/img-{i}{suffix}"
        for label, n in enumerate(originals_per_class) for i in range(n) for suffix in ("", "_aug0")
    ])
    return np.arange(len(ids)), ids


def test_reference_covers_all_classes_with_originals_only():
    counts = [2893, 8153, 1076, 4809]
    rows, ids = _dataset(counts)
    sample = drift_report._sample_reference(rows, ids)
    assert len(sample) == drift_report.REFERENCE_SAMPLE_SIZE
    assert not any("_aug" in i for i in ids[sample])
    shares = np.bincount([int(i[1]) for i in ids[sample]], minlength=4) / len(sample)
    np.testing.assert_allclose(shares, np.array(counts) / sum(counts), atol=0.06)
    np.testing.assert_array_equal(sample, drift_report._sample_reference(rows, ids))


def test_reference_smaller_than_sample_size():
    assert drift_report._sample_reference(*_dataset([5])).tolist() == [0, 2, 4, 6, 8]
