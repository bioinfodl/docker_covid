"""Look for copies of the same X-ray on both sides of the train/test split.

Two steps, because comparing every pair in detail would take too long:
1. each image is compared to all others as a small thumbnail, to keep its closest ones;
2. those candidates are compared on their fine details (ribs, vessels), which differ between
   two people even when the overall shape of the chest is alike. Brightness, contrast and a
   shift of a few pixels do not matter.

It does not find mirrored, rotated or strongly cropped copies, nor two different X-rays of
the same patient.

Reads  : data/augmented/{train,test} (run augment.py first)
Writes : outputs/duplicates/{report.json, pairs.csv, pairs_<score>.png}
"""
import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ds_covid.paths import AUGMENTED_DIR, OUTPUTS_DIR  # noqa: E402
from ds_covid.splitting import sample_id, source_id  # noqa: E402

REPORT_DIR = OUTPUTS_DIR / "duplicates"
SIZE = 128             # side of the images compared in detail
THUMBNAIL = 32
SHIFT = 8              # pixels, at SIZE
DETAIL_SIGMA = 4       # blur removed to keep only the details
NEIGHBOURS = 5         # candidates kept per image and per kind of thumbnail
CHUNK = 1024
REPORTED_SCORE = 0.5   # pairs listed in pairs.csv
THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 0.95)
SHEET_PAIRS = 8        # pairs drawn per score range, to check the scores by eye


def read_image(path: Path) -> tuple[np.ndarray, str]:
    """Return the resized image, and a hash of its original pixels."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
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


def summarize(pairs: list, ids: list[str], splits: list[str]) -> dict:
    """Count the images concerned: across the split, and with contradictory classes."""
    across, copied_test = 0, {}
    other_class = 0
    for i, j, _ in pairs:
        class_i, class_j = ids[i].split("/")[0], ids[j].split("/")[0]
        other_class += class_i != class_j
        if splits[i] == splits[j]:
            continue
        across += 1
        test = i if splits[i] == "test" else j
        copied_test[ids[test]] = ids[test].split("/")[0]
    per_class = {c: list(copied_test.values()).count(c) for c in sorted(set(copied_test.values()))}
    return {
        "pairs": len(pairs),
        "pairs_across_split": across,
        "pairs_with_different_classes": other_class,
        "test_images_with_a_copy_in_train": len(copied_test),
        "test_images_with_a_copy_in_train_per_class": per_class,
    }


def draw_pairs(pairs: list, images: np.ndarray, path: Path) -> None:
    """Draw pairs side by side, one per row of two images, four rows per column."""
    tiles = []
    for i, j, score in pairs:
        tile = np.hstack([images[i], images[j]])
        tile = cv2.copyMakeBorder(tile, 20, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
        cv2.putText(tile, f"{score:.3f}", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1)
        tiles.append(tile)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    cv2.imwrite(str(path), np.hstack([np.vstack(tiles[c:c + 4]) for c in range(0, len(tiles), 4)]))


def main() -> None:
    """Compare every original image of the dataset with the others."""
    paths = [
        p for p in sorted(AUGMENTED_DIR.glob("*/*/images/*.png"))
        if source_id(sample_id(p)) == sample_id(p)  # variants are copies by design
    ]
    if len(paths) < 2:
        raise FileNotFoundError(f"No image in {AUGMENTED_DIR}: run augment.py first")
    ids = [sample_id(p) for p in paths]
    splits = [p.parents[2].name for p in paths]
    with ThreadPoolExecutor() as pool:
        loaded = list(pool.map(read_image, paths))
    images = np.stack([image for image, _ in loaded])
    print(f"[INFO] {len(images)} images lues", flush=True)

    groups: dict[str, list[int]] = {}
    for index, (_, digest) in enumerate(loaded):
        groups.setdefault(digest, []).append(index)
    identical = [
        (i, j, 1.0) for g in groups.values() for n, i in enumerate(g) for j in g[n + 1:]
    ]
    pairs = find_pairs(images)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best = np.full(len(images), -1.0)
    for i, j, score in pairs:
        best[i], best[j] = max(best[i], score), max(best[j], score)
    counts, edges = np.histogram(best, bins=np.linspace(-1, 1, 41))
    report = {
        "images": len(images),
        "test_images": splits.count("test"),
        "identical_pixels": summarize(identical, ids, splits),
        "similar_details": {
            str(t): summarize([p for p in pairs if p[2] >= t], ids, splits) for t in THRESHOLDS
        },
        "best_score_histogram": {
            f"{low:.2f}": int(n) for low, n in zip(edges, counts, strict=False) if n
        },
    }
    (REPORT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(REPORT_DIR / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["score", "image_1", "split_1", "image_2", "split_2"])
        writer.writerows(
            [f"{s:.4f}", ids[i], splits[i], ids[j], splits[j]]
            for i, j, s in pairs if s >= REPORTED_SCORE
        )
    rng = np.random.default_rng(0)
    for low in np.arange(0.3, 1.0, 0.1):
        band = [p for p in pairs if low <= p[2] < low + 0.1]
        if band:
            chosen = sorted(rng.choice(len(band), min(SHEET_PAIRS, len(band)), replace=False))
            draw_pairs([band[c] for c in chosen], images, REPORT_DIR / f"pairs_{low:.1f}.png")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
