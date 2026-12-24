"""Resumable training: everything needed to continue after an interruption.

keras.callbacks.BackupAndRestore is not enough here: it forgets the state of
EarlyStopping / ReduceLROnPlateau and knows nothing about the two U-Net phases.

A checkpoint is one .npz file replaced atomically, so an interruption while writing
leaves the previous one intact. It lives outside the DVC outputs, which DVC deletes
before running a stage. The batch order is not saved: a resumed run is equivalent to an
uninterrupted one, not bit-identical.
"""

import json
import os
import shutil
import time
from collections.abc import Iterable, Sequence
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import tensorflow as tf

INTERRUPTED_EXIT_CODE = 75  # EX_TEMPFAIL: run the same command again to continue
DEADLINE_ENV = "DS_COVID_DEADLINE"

_CALLBACK_STATE = {
    tf.keras.callbacks.EarlyStopping: ("wait", "best", "best_epoch", "stopped_epoch"),
    tf.keras.callbacks.ReduceLROnPlateau: ("wait", "best", "cooldown_counter"),
    tf.keras.callbacks.ModelCheckpoint: ("best",),
}


def compute_fingerprint(params: dict, files: Iterable[Path]) -> str:
    """Hash the parameters and the full content of the data and code files used."""
    digest = sha256(json.dumps(params, sort_keys=True).encode())
    for path in files:
        with open(path, "rb") as f:
            digest.update(file_digest(f, "sha256").digest())
    return digest.hexdigest()


def _state_fields(callback) -> Sequence[str]:
    """Return the attributes to save for a callback, empty when it has no state."""
    for cls, fields in _CALLBACK_STATE.items():
        if isinstance(callback, cls):
            return fields
    return ()


def _to_json(value):
    """Convert numpy scalars, which json refuses."""
    return value.item() if isinstance(value, np.generic) else value


class CheckpointStore:
    """Reads and writes the checkpoint of one training stage."""

    def __init__(self, directory: Path, fingerprint: str):
        self.directory = directory
        self.fingerprint = fingerprint
        self.path = directory / "state.npz"
        self.meta: dict | None = None
        self.arrays: dict[str, list[np.ndarray]] = {}
        directory.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        """Load the checkpoint, unless it belongs to other parameters, data or code."""
        if not self.path.exists():
            return
        with np.load(self.path) as content:
            meta = json.loads(str(content["meta"]))
            if meta["fingerprint"] != self.fingerprint:
                print(
                    "[WARN] Checkpoint ignoré : paramètres, données ou code différents. "
                    "L'entraînement repart de zéro.",
                    flush=True,
                )
                return
            self.arrays = {
                group: [content[f"{group}_{i}"] for i in range(size)]
                for group, size in meta["sizes"].items()
            }
        self.meta = meta
        print(f"[INFO] Reprise : phase {meta['phase']}, epoch {meta['next_epoch'] + 1}", flush=True)

    def save(self, arrays: dict[str, list[np.ndarray]], **meta) -> None:
        """Replace the checkpoint atomically."""
        meta |= {
            "fingerprint": self.fingerprint,
            "sizes": {group: len(values) for group, values in arrays.items()},
        }
        flat = {f"{g}_{i}": v for g, values in arrays.items() for i, v in enumerate(values)}
        tmp_path = self.directory / "state.tmp.npz"
        np.savez(tmp_path, meta=json.dumps(meta), **flat)
        os.replace(tmp_path, self.path)
        self.meta, self.arrays = meta, arrays

    def in_phase(self, phase: str) -> bool:
        """Tell whether the checkpoint was written during this phase."""
        return self.meta is not None and self.meta["phase"] == phase

    def clear(self) -> None:
        """Delete the checkpoint once the stage has succeeded."""
        shutil.rmtree(self.directory)


class ResumableTraining(tf.keras.callbacks.Callback):
    """Saves the state after each epoch and restores it when training starts.

    Must be the LAST callback: the others reset themselves in on_train_begin, and must
    have processed the epoch before it is saved.
    """

    def __init__(self, store: CheckpointStore, phase: str, callbacks: Sequence, extra: dict | None = None):
        super().__init__()
        self.store = store
        self.phase = phase
        self.stateful = [c for c in callbacks if _state_fields(c)]
        self.extra = extra or {}
        self.resuming = store.in_phase(phase)
        self.initial_epoch = store.meta["next_epoch"] if self.resuming else 0
        self.epochs_run = self.initial_epoch
        self._epoch_started_at = 0.0

    def on_train_begin(self, logs=None):
        """Restore weights, optimizer (learning rate included) and callback states."""
        if not self.resuming:
            return
        arrays = self.store.arrays
        self.model.set_weights(arrays["model"])
        if not self.model.optimizer.built:
            self.model.optimizer.build(self.model.trainable_variables)
        for variable, value in zip(self.model.optimizer.variables, arrays["optimizer"], strict=True):
            variable.assign(value)
        for callback, state in zip(self.stateful, self.store.meta["callbacks"], strict=True):
            for field, value in state.items():
                setattr(callback, field, value)
            if isinstance(callback, tf.keras.callbacks.EarlyStopping):
                callback.best_weights = arrays["best"] or None

    def on_epoch_begin(self, epoch, logs=None):
        """Time the epoch, to know whether another one fits before the deadline."""
        self._epoch_started_at = time.time()

    def on_epoch_end(self, epoch, logs=None):
        """Save, then stop cleanly if the next epoch would outlive the session."""
        self.epochs_run = epoch + 1
        finished = bool(self.model.stop_training) or epoch + 1 >= self.params["epochs"]
        best = next(
            (c.best_weights for c in self.stateful if isinstance(c, tf.keras.callbacks.EarlyStopping)),
            None,
        )
        self.store.save(
            {
                "model": self.model.get_weights(),
                "optimizer": [v.numpy() for v in self.model.optimizer.variables],
                "best": best or [],
            },
            phase=self.phase,
            next_epoch=epoch + 1,
            callbacks=[
                {field: _to_json(getattr(c, field)) for field in _state_fields(c)}
                for c in self.stateful
            ],
            finished=finished,
            extra=self.extra,
        )
        deadline = os.environ.get(DEADLINE_ENV)
        now = time.time()
        if not finished and deadline and now + (now - self._epoch_started_at) > float(deadline):
            print(
                f"[WARN] Temps de session presque écoulé : arrêt après l'epoch {epoch + 1}. "
                "Relancer dvc repro pour reprendre.",
                flush=True,
            )
            raise SystemExit(INTERRUPTED_EXIT_CODE)


def fit_resumable(model, train_seq, val_seq, epochs: int, callbacks: list, store: CheckpointStore,
                  phase: str, extra: dict | None = None) -> int:
    """Run model.fit(), continuing the checkpoint of this phase. Returns epochs run in total."""
    resumable = ResumableTraining(store, phase, callbacks, extra)
    # Interrupted right after its last epoch: only let the callbacks restore the best weights.
    finished = resumable.resuming and store.meta["finished"]
    model.fit(
        train_seq,
        validation_data=val_seq,
        initial_epoch=resumable.initial_epoch,
        epochs=resumable.initial_epoch if finished else epochs,
        callbacks=[*callbacks, resumable],
        shuffle=False,  # MemmapSequence already shuffles its samples at each epoch
        verbose=0,
    )
    return resumable.epochs_run
