"""Find copies of the same X-ray, stored under several names in the dataset.

Two steps, because comparing every pair in detail would take too long:
1. each image is compared to all others as a small thumbnail, to keep its closest ones;
2. those candidates are compared on their fine details (ribs, vessels), which differ between
   two people even when the overall shape of the chest is alike. Brightness, contrast and a
   shift of a few pixels do not matter.

It does not find mirrored, rotated or strongly cropped copies, nor two different X-rays of
the same patient.
"""
import hashlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIZE = 128             # side of the images compared in detail
THUMBNAIL = 32
SHIFT = 8              # pixels, at SIZE
DETAIL_SIGMA = 4       # blur removed to keep only the details
NEIGHBOURS = 5         # candidates kept per image and per kind of thumbnail
CHUNK = 1024

Pair = tuple[int, int, float]


def read_image(path: Path) -> tuple[np.ndarray, str]:
    """Return the resized image, and a hash of its original pixels.

    An unreadable file looks like no other: reporting it is the caller's job.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return np.zeros((SIZE, SIZE), "uint8"), str(path)
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA), digest


def keep_details(image: np.ndarray) -> np.ndarray:
    """Remove the overall shape. Extremes are clipped: written labels would dominate."""
    image = image.astype("float32")
    details = image - cv2.GaussianBlur(image, (0, 0), DETAIL_SIGMA)
    limit = 3 * details.std()
    return np.clip(details, -limit, limit)


def to_unit_vectors(images: np.ndarray) -> np.ndarray:
    """Flatten into thumbnails whose dot product is a correlation."""
    small = np.stack([
        cv2.resize(i.astype("float32"), (THUMBNAIL, THUMBNAIL), interpolation=cv2.INTER_AREA).ravel()
        for i in images
    ])
    small -= small.mean(axis=1, keepdims=True)
    return small / np.maximum(np.linalg.norm(small, axis=1, keepdims=True), 1e-6)


def find_candidates(vectors: np.ndarray) -> set[tuple[int, int]]:
    """Pair each image with its closest ones."""
    k = min(NEIGHBOURS, len(vectors) - 1)
    pairs = set()
    for start in range(0, len(vectors), CHUNK):
        similarity = vectors[start:start + CHUNK] @ vectors.T
        rows = np.arange(len(similarity))
        similarity[rows, start + rows] = -np.inf
        closest = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        pairs.update(
            (min(start + i, int(j)), max(start + i, int(j))) for i in rows for j in closest[i]
        )
    return pairs


def compare_details(first: np.ndarray, second: np.ndarray) -> float:
    """Best correlation between the details of two images, within SHIFT pixels."""
    centre = first[SHIFT:-SHIFT, SHIFT:-SHIFT]
    return float(cv2.matchTemplate(second, centre, cv2.TM_CCOEFF_NORMED).max())


def find_pairs(images: np.ndarray) -> list[tuple[int, int, float]]:
    """Return the candidate pairs and their score, best first."""
    details = np.stack([keep_details(i) for i in images])
    candidates = sorted(
        find_candidates(to_unit_vectors(images)) | find_candidates(to_unit_vectors(details))
    )
    print(f"[INFO] {len(candidates)} paires à comparer en détail", flush=True)
    with ThreadPoolExecutor() as pool:
        scores = pool.map(
            lambda p: compare_details(details[p[0]], details[p[1]]), candidates, chunksize=256
        )
        pairs = [(i, j, s) for (i, j), s in zip(candidates, scores, strict=True)]
    return sorted(pairs, key=lambda p: -p[2])


def read_images(paths: Sequence[Path]) -> tuple[np.ndarray, list[str]]:
    """Read many images at once. Returns the images and the hashes of their pixels."""
    with ThreadPoolExecutor() as pool:
        loaded = list(pool.map(read_image, paths))
    return np.stack([image for image, _ in loaded]), [digest for _, digest in loaded]


def find_identical(digests: Sequence[str]) -> list[Pair]:
    """Return the pairs of images with the same pixels."""
    groups: dict[str, list[int]] = {}
    for index, digest in enumerate(digests):
        groups.setdefault(digest, []).append(index)
    return [(i, j, 1.0) for g in groups.values() for n, i in enumerate(g) for j in g[n + 1:]]


def select_copies(pairs: Sequence[Pair], is_test: Sequence[bool]) -> list[int]:
    """Return the training images to remove so that each X-ray is learnt at most once.

    A group of copies keeps its first training image, or none if the test has one of them.
    Test images are never removed: scores stay comparable from one run to the next.
    """
    parent = list(range(len(is_test)))

    def find_root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    for i, j, _ in pairs:
        low, high = sorted((find_root(i), find_root(j)))
        parent[high] = low
    groups: dict[int, list[int]] = {}
    for index in range(len(is_test)):
        groups.setdefault(find_root(index), []).append(index)

    removed = []
    for group in groups.values():
        training = [i for i in group if not is_test[i]]
        removed += training if len(training) < len(group) else training[1:]
    return sorted(removed)


def find_training_copies(
    train: Sequence[Path], test: Sequence[Path], min_score: float
) -> set[Path]:
    """Return the training files to leave out, see select_copies."""
    paths = [*train, *test]
    if len(paths) < 2:
        return set()
    images, digests = read_images(paths)
    similar = [p for p in find_pairs(images) if p[2] >= min_score]
    is_test = [False] * len(train) + [True] * len(test)
    return {paths[i] for i in select_copies(find_identical(digests) + similar, is_test)}
