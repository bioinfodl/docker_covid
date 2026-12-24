"""The drift reference must represent every class, reproducibly."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import drift_report  # noqa: E402


def test_reference_covers_all_classes_of_class_sorted_data():
    labels = np.repeat([0, 1, 2, 3], [11572, 32612, 4304, 19236])
    sample = drift_report._sample_reference(labels)
    assert len(sample) == drift_report.REFERENCE_SAMPLE_SIZE
    shares = np.bincount(sample, minlength=4) / len(sample)
    np.testing.assert_allclose(shares, np.bincount(labels) / len(labels), atol=0.06)
    np.testing.assert_array_equal(sample, drift_report._sample_reference(labels))


def test_reference_smaller_than_sample_size():
    assert drift_report._sample_reference(np.arange(10)).tolist() == list(range(10))
