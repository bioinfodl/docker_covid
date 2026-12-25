"""Training shared between two devices (two logical CPUs, see conftest.py)."""
import numpy as np
import pytest
import tensorflow as tf
from ds_covid.checkpointing import DEADLINE_ENV, CheckpointStore, fit_resumable
from ds_covid.data import MemmapSequence
from ds_covid.devices import create_strategy, drop_unshareable_samples

EPOCHS = 3


@pytest.mark.parametrize(
    ("samples", "kept"), [(32, 32), (33, 32), (34, 34), (47, 47)]
)
def test_drops_only_a_last_batch_too_small_to_share(samples, kept):
    assert len(drop_unshareable_samples(np.arange(samples), batch_size=16, replicas=2)) == kept


def test_one_device_keeps_every_sample():
    assert len(drop_unshareable_samples(np.arange(33), batch_size=16, replicas=1)) == 33


@pytest.mark.parametrize(("gpus", "mirrored"), [(0, False), (1, False), (2, True)])
def test_strategy_follows_the_number_of_gpus(monkeypatch, gpus, mirrored):
    monkeypatch.setattr(tf.config, "list_physical_devices", lambda _: ["gpu"] * gpus)
    monkeypatch.setattr(tf.distribute, "MirroredStrategy", lambda: "mirrored")
    assert (create_strategy() == "mirrored") is mirrored


def _fit(directory, samples):
    """Train a small model with BatchNormalization on both devices."""
    strategy = tf.distribute.MirroredStrategy(["CPU:0", "CPU:1"])
    tf.keras.utils.set_random_seed(0)
    x = np.random.default_rng(0).normal(size=(64, 4)).astype("float32")
    indices = drop_unshareable_samples(np.arange(samples), 16, strategy.num_replicas_in_sync)
    train = MemmapSequence(x, x[:, :1], 16, False, indices)
    val = MemmapSequence(x, x[:, :1], 16, False, np.arange(48, 64))
    with strategy.scope():
        model = tf.keras.Sequential([
            tf.keras.Input((4,)),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dense(1),
        ])
        model.compile(tf.keras.optimizers.Adam(0.05), loss="mse")
    fit_resumable(model, train, val, EPOCHS, [tf.keras.callbacks.EarlyStopping(patience=5)],
                  CheckpointStore(directory, "f"), "train")
    return model


def test_two_devices_resume_like_an_uninterrupted_training(tmp_path, monkeypatch):
    expected = _fit(tmp_path / "full", samples=33)  # 33: one sample alone in the last batch
    assert all(np.isfinite(w).all() for w in expected.get_weights())

    monkeypatch.setenv(DEADLINE_ENV, "1")  # already past: stops after one epoch
    for _ in range(EPOCHS - 1):
        with pytest.raises(SystemExit):
            _fit(tmp_path / "cut", samples=33)
    resumed = _fit(tmp_path / "cut", samples=33)
    for actual, wanted in zip(resumed.get_weights(), expected.get_weights(), strict=True):
        np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-6)
