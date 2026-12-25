"""On-the-fly augmentation of training batches."""
import numpy as np
import pytest
from ds_covid.augmentation import make_batch_augmenter
from ds_covid.data import MemmapSequence

PARAMS = {
    "random_seed": 0, "rotation_range": 15, "zoom_range": [0.9, 1.1],
    "brightness_range": [1.0, 1.0], "flip_horizontal": True,
}


@pytest.fixture
def batch():
    """Four bright rectangles off centre, and their masks."""
    masks = np.zeros((4, 64, 64, 1), "uint8")
    masks[:, 15:45, 8:28] = 1
    return masks * 200, masks


def test_mask_follows_its_image(batch):
    images, masks = make_batch_augmenter(PARAMS, with_masks=True)(*batch)
    assert images.shape == masks.shape == batch[0].shape
    assert images.dtype == masks.dtype == np.uint8
    assert set(np.unique(masks)) == {0, 1}
    assert not np.array_equal(masks, batch[1])
    # They only differ on the outline, blurred in the image; another mask gives about 0.83
    assert np.mean((images > 100) == (masks == 1)) > 0.97


def test_every_reading_differs_and_the_source_is_untouched(batch):
    source = batch[0].copy()
    labels = np.arange(4)
    sequence = MemmapSequence(
        batch[0], labels, 4, False, augment=make_batch_augmenter(PARAMS, with_masks=False)
    )
    (first, first_labels), (second, _) = sequence[0], sequence[0]
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(first_labels, labels)
    np.testing.assert_array_equal(batch[0], source)


def test_same_seed_gives_the_same_images(batch):
    first, second = (make_batch_augmenter(PARAMS, with_masks=False)(batch[0], None)[0] for _ in range(2))
    np.testing.assert_array_equal(first, second)
