"""Training on every GPU of the machine."""

import numpy as np
import tensorflow as tf


def create_strategy() -> tf.distribute.Strategy:
    """Share each batch between the GPUs when there are several, else change nothing."""
    if len(tf.config.list_physical_devices("GPU")) > 1:
        return tf.distribute.MirroredStrategy()
    return tf.distribute.get_strategy()


def drop_unshareable_samples(indices: np.ndarray, batch_size: int, replicas: int) -> np.ndarray:
    """Remove the last batch when it has fewer samples than there are GPUs.

    A GPU without any sample yields a NaN loss, and NaN weights through BatchNormalization.
    """
    remainder = len(indices) % batch_size
    return indices[: len(indices) - remainder] if remainder < replicas else indices
