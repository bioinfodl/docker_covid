"""Stage DVC 1/4 — Split train/test + data augmentation.

Lit  : data/raw/COVID-19_Radiography_Dataset/{classe}/{images,masks}/
Écrit: data/augmented/{train,test}/{classe}/{images,masks}/ + outputs/removed_copies.txt

Le split train/test est fait ICI, sur les images brutes, avant toute
augmentation — seul le train est augmenté (original + variantes), le test
ne contient que les originaux. Sinon une image et sa variante augmentée
(quasi-identiques) pourraient se retrouver de part et d'autre du split,
et le modèle "reconnaîtrait" en test des quasi-doublons vus à l'entraînement.

Même raison pour les radios que le dataset contient en plusieurs copies : l'entraînement n'en
garde qu'une, ou aucune si le test en a une. Le test n'est pas modifié.
(docs/experiments/2027-01-01-duplicates.md)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from sklearn.model_selection import train_test_split
from tqdm import tqdm

TRAINER_ROOT = Path(__file__).parent.parent
REPO_ROOT = TRAINER_ROOT.parent
sys.path.insert(0, str(TRAINER_ROOT / "src"))

from ds_covid.augmentation import augment_pair  # noqa: E402
from ds_covid.duplicates import find_training_copies  # noqa: E402
from ds_covid.paths import (  # noqa: E402
    AUGMENTED_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
    RAW_DIR,
)
from ds_covid.splitting import sample_id  # noqa: E402

OUT_DIR = AUGMENTED_DIR
STATS_FILE = OUTPUTS_DIR / "augment_stats.json"
REMOVED_FILE = OUTPUTS_DIR / "removed_copies.txt"


def load_params() -> dict:
    with open(PARAMS_FILE, encoding="utf-8") as f:
        all_params = yaml.safe_load(f)
    return all_params["augment"], all_params["preprocess"]


def write_pair(img_path: Path, mask_path: Path, out_images_dir: Path, out_masks_dir: Path):
    """Copie une image + son mask (inchangés) vers le dossier de sortie. Renvoie (img, mask) en mémoire."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[WARN] {img_path.name}: image illisible", flush=True)
        return None

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None

    cv2.imwrite(str(out_images_dir / img_path.name), img)
    if mask is not None:
        cv2.imwrite(str(out_masks_dir / img_path.name), mask)
    return img, mask


def split_dataset(prep_params: dict) -> dict[str, tuple[list[Path], list[Path]]]:
    """Sépare les images brutes de chaque classe en (train, test)."""
    max_samples = prep_params["max_samples_per_class"]
    if max_samples is not None and max_samples <= 0:
        raise ValueError("preprocess.max_samples_per_class must be null/None or a positive integer")
    split = {}
    for class_name in prep_params["classes"]:
        images_dir = RAW_DIR / class_name / "images"
        if not images_dir.exists():
            print(f"[WARN] Dossier absent : {images_dir}", flush=True)
            continue
        files = sorted(images_dir.glob("*.png"))[:max_samples]
        split[class_name] = tuple(train_test_split(
            files, test_size=prep_params["test_split"], random_state=prep_params["random_seed"]
        ))
    return split


def remove_copies(split: dict, min_score: float | None) -> tuple[dict, list[Path]]:
    """Écarte du train les copies d'une même radio. Renvoie le split corrigé et les fichiers écartés."""
    if min_score is None:
        return split, []
    train = [f for files, _ in split.values() for f in files]
    test = [f for _, files in split.values() for f in files]
    copies = find_training_copies(train, test, min_score)
    kept = {
        name: ([f for f in files if f not in copies], test_files)
        for name, (files, test_files) in split.items()
    }
    return kept, [f for f in train if f in copies]


def main() -> None:
    aug_params, prep_params = load_params()
    variants = aug_params["variants_per_image"]
    rotation_range = aug_params["rotation_range"]
    zoom_range = tuple(aug_params["zoom_range"])
    brightness_range = tuple(aug_params["brightness_range"])
    flip_horizontal = aug_params["flip_horizontal"]
    seed = aug_params["random_seed"]

    classes = prep_params["classes"]
    print("[INFO] Split train/test + augmentation démarrés", flush=True)
    counts = {"train": {}, "test": {}}

    split, removed = remove_copies(split_dataset(prep_params), prep_params["duplicate_min_score"])
    print(f"[INFO] {len(removed)} copies écartées du train", flush=True)

    for class_name, (train_files, test_files) in split.items():
        class_label = classes[class_name]
        masks_dir = RAW_DIR / class_name / "masks"
        print(f"[INFO] {class_name} : {len(train_files)} train / {len(test_files)} test (avant augmentation)", flush=True)

        # --- Test : originaux uniquement, jamais augmentés ---
        out_images_dir = OUT_DIR / "test" / class_name / "images"
        out_masks_dir = OUT_DIR / "test" / class_name / "masks"
        out_images_dir.mkdir(parents=True, exist_ok=True)
        out_masks_dir.mkdir(parents=True, exist_ok=True)

        written = 0
        for f in tqdm(test_files, desc=f"Test {class_name}"):
            if write_pair(f, masks_dir / f.name, out_images_dir, out_masks_dir) is not None:
                written += 1
        counts["test"][class_name] = written

        # --- Train : original + variantes augmentées ---
        out_images_dir = OUT_DIR / "train" / class_name / "images"
        out_masks_dir = OUT_DIR / "train" / class_name / "masks"
        out_images_dir.mkdir(parents=True, exist_ok=True)
        out_masks_dir.mkdir(parents=True, exist_ok=True)

        written = 0
        for idx, f in enumerate(tqdm(train_files, desc=f"Train {class_name}")):
            result = write_pair(f, masks_dir / f.name, out_images_dir, out_masks_dir)
            if result is None:
                continue
            img, mask = result
            written += 1

            # Variantes augmentées, seedées par (seed, classe, index, variante) pour la reproductibilité
            for i in range(variants):
                rng = np.random.default_rng([seed, class_label, idx, i])
                img_aug, mask_aug = augment_pair(
                    img, mask, rng,
                    rotation_range=rotation_range,
                    zoom_range=zoom_range,
                    brightness_range=brightness_range,
                    flip_horizontal=flip_horizontal,
                )
                out_name = f"{f.stem}_aug{i}{f.suffix}"
                cv2.imwrite(str(out_images_dir / out_name), img_aug)
                if mask_aug is not None:
                    cv2.imwrite(str(out_masks_dir / out_name), mask_aug)
                written += 1

        counts["train"][class_name] = written

    stats = {
        "train_total": sum(counts["train"].values()),
        "test_total": sum(counts["test"].values()),
        "train_per_class": counts["train"],
        "test_per_class": counts["test"],
        "removed_train_copies": len(removed),
        "variants_per_image": variants,
    }
    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    REMOVED_FILE.write_text("".join(f"{sample_id(f)}\n" for f in removed), encoding="utf-8")

    print(f"[INFO] Train={stats['train_total']}  Test={stats['test_total']}", flush=True)
    print(f"[INFO] Sauvegardé dans {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
