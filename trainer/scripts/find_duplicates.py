"""Look for copies of the same X-ray in the dataset, above all across the train/test split.

augment.py already leaves training copies out (preprocess.duplicate_min_score): run this to
check what is left, or to choose that score. Method and limits: ds_covid/duplicates.py.

Reads  : data/augmented/{train,test} (run augment.py first)
Writes : outputs/duplicates/{report.json, pairs.csv, pairs_<score>.png}
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ds_covid.duplicates import find_identical, find_pairs, read_images  # noqa: E402
from ds_covid.paths import AUGMENTED_DIR, OUTPUTS_DIR  # noqa: E402
from ds_covid.splitting import sample_id, source_id  # noqa: E402

REPORT_DIR = OUTPUTS_DIR / "duplicates"
REPORTED_SCORE = 0.5   # pairs listed in pairs.csv
THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 0.95)
SHEET_PAIRS = 8        # pairs drawn per score range, to check the scores by eye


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
    images, digests = read_images(paths)
    print(f"[INFO] {len(images)} images lues", flush=True)
    identical = find_identical(digests)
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
