"""Streams preprocessed samples to .npy files, leaving out the ones that fail."""

from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

_COPY_CHUNK = 256


def _truncate(path: Path, length: int) -> None:
    """Shrink the first axis of a .npy file to `length`, chunk by chunk."""
    source = np.load(path, mmap_mode="r")
    if len(source) == length:
        return
    tmp_path = path.with_suffix(".tmp.npy")
    target = open_memmap(tmp_path, mode="w+", dtype=source.dtype, shape=(length, *source.shape[1:]))
    for start in range(0, length, _COPY_CHUNK):
        stop = min(start + _COPY_CHUNK, length)
        target[start:stop] = source[start:stop]
    target.flush()
    del source, target
    tmp_path.replace(path)


def write_samples(
    names: Sequence[str],
    load_sample: Callable[[int], tuple[np.ndarray, ...]],
    out_paths: Sequence[Path],
    sample_shape: tuple[int, ...],
    dtype: str,
    max_failed_ratio: float,
    desc: str,
) -> list[int]:
    """Write load_sample(i) for every names[i], one output file per returned array.

    A sample whose loading fails is skipped, never stored as a blank image that would
    keep its label. Returns the indices actually written, in order, so that callers can
    align labels and ids. Raises RuntimeError above `max_failed_ratio`: that many
    failures means broken input, not a few bad files.
    """
    n_samples = len(names)
    arrays = [open_memmap(p, mode="w+", dtype=dtype, shape=(n_samples, *sample_shape)) for p in out_paths]
    kept: list[int] = []
    for i in tqdm(range(n_samples), desc=desc):
        try:
            sample = load_sample(i)
        except (OSError, ValueError, cv2.error) as error:
            print(f"[WARN] {desc} : {names[i]} écartée : {error}", flush=True)
            continue
        for array, values in zip(arrays, sample, strict=True):
            array[len(kept)] = values
        kept.append(i)
    for array in arrays:
        array.flush()
    del arrays

    n_failed = n_samples - len(kept)
    if n_failed > max_failed_ratio * n_samples:
        raise RuntimeError(
            f"{desc} : {n_failed}/{n_samples} images en échec (maximum toléré : {max_failed_ratio:.1%})"
        )
    for path in out_paths:
        _truncate(path, len(kept))
    return kept
