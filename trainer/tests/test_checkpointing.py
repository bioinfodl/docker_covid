"""An interrupted then resumed training must end where an uninterrupted one does."""
import numpy as np
import pytest
import tensorflow as tf
from ds_covid.checkpointing import (
    DEADLINE_ENV,
    INTERRUPTED_EXIT_CODE,
    CheckpointStore,
    compute_fingerprint,
    fit_resumable,
)
from ds_covid.data import MemmapSequence

EPOCHS = 6


def _model():
    tf.keras.utils.set_random_seed(0)
    model = tf.keras.Sequential([
        tf.keras.Input((4,)),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dense(1),
    ])
    model.compile(tf.keras.optimizers.Adam(0.05), loss="mse")
    return model


def _callbacks(directory, patience=5):
    return [
        tf.keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.5),
        tf.keras.callbacks.ModelCheckpoint(directory / "best.keras", save_best_only=True),
    ]


def _data(shuffle=False):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(48, 4)).astype("float32"), rng.normal(size=(48, 1)).astype("float32")
    return MemmapSequence(x, y, 8, shuffle, np.arange(32)), MemmapSequence(x, y, 8, False, np.arange(32, 48))


def _fit(directory, patience=5, fingerprint="f"):
    store = CheckpointStore(directory, fingerprint)
    model, callbacks = _model(), _callbacks(directory, patience)
    epochs_run = fit_resumable(model, *_data(), EPOCHS, callbacks, store, "train")
    return model, callbacks, epochs_run


def _interrupt_each_epoch(monkeypatch):
    monkeypatch.setenv(DEADLINE_ENV, "1")  # already past: stops after one epoch


@pytest.mark.parametrize("patience", [5, 1])
def test_resumed_training_equals_uninterrupted(tmp_path, monkeypatch, patience):
    expected, expected_callbacks, expected_epochs = _fit(tmp_path / "full", patience)

    _interrupt_each_epoch(monkeypatch)
    for _ in range(expected_epochs - 1):
        with pytest.raises(SystemExit) as stop:
            _fit(tmp_path / "cut", patience)
        assert stop.value.code == INTERRUPTED_EXIT_CODE
    model, callbacks, epochs_run = _fit(tmp_path / "cut", patience)

    assert epochs_run == expected_epochs
    for actual, wanted in zip(model.get_weights(), expected.get_weights(), strict=True):
        np.testing.assert_array_equal(actual, wanted)
    assert callbacks[2].best == expected_callbacks[2].best
    assert float(model.optimizer.learning_rate) == float(expected.optimizer.learning_rate)


def test_interruption_after_the_last_epoch_only_restores_the_best_weights(tmp_path):
    expected, _, epochs_run = _fit(tmp_path, patience=1)  # checkpoint left in place
    model, _, resumed_epochs = _fit(tmp_path, patience=1)
    assert resumed_epochs == epochs_run
    for actual, wanted in zip(model.get_weights(), expected.get_weights(), strict=True):
        np.testing.assert_array_equal(actual, wanted)


def test_zero_epochs_leaves_the_model_untouched(tmp_path):
    """segmentation.fine_tune_epochs: 0 disables the second phase of the U-Net."""
    model = _model()
    before = model.get_weights()
    store = CheckpointStore(tmp_path, "f")
    assert fit_resumable(model, *_data(), 0, _callbacks(tmp_path), store, "train") == 0
    for actual, wanted in zip(model.get_weights(), before, strict=True):
        np.testing.assert_array_equal(actual, wanted)


def test_checkpoint_of_other_parameters_is_ignored(tmp_path, monkeypatch, capsys):
    _interrupt_each_epoch(monkeypatch)
    with pytest.raises(SystemExit):
        _fit(tmp_path)
    assert CheckpointStore(tmp_path, "f").in_phase("train")
    assert not CheckpointStore(tmp_path, "other").in_phase("train")
    assert "Checkpoint ignoré" in capsys.readouterr().out


def test_fingerprint_follows_params_and_file_content(tmp_path):
    data = tmp_path / "x.npy"
    data.write_bytes(b"a")
    first = compute_fingerprint({"lr": 1}, [data])
    assert first == compute_fingerprint({"lr": 1}, [data])
    assert first != compute_fingerprint({"lr": 2}, [data])
    data.write_bytes(b"b")
    assert first != compute_fingerprint({"lr": 1}, [data])
