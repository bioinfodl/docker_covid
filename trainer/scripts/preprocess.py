"""Stage DVC 2/4 — Prétraitement des images.

Lit  : data/augmented/{train,test}/{classe}/{images,masks}/  (sortie du stage augment,
       déjà splittée — le split train/test est fait dans augment.py, avant augmentation)
       data/predicted_masks/{train,test}/{classe}/  (masks prédits, stage predict_masks)
Écrit: data/processed/{X,y}_{train,test}.npy + ids_train.npy ("classe/nom", pour le
       split train/val par image d'origine)

Masks utilisés pour découper les poumons :
- entraînement : ceux des U-Nets auxiliaires, ou du dataset (preprocess.train_masks) ;
- test : toujours ceux du U-Net final, comme dans l'API.

Pipeline par image (voir ds_covid.preprocessing.process_single_image) :
  denoising (optionnel) → masking + crop poumons (optionnel) → CLAHE (optionnel) → resize
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

TRAINER_ROOT = Path(__file__).parent.parent
REPO_ROOT = TRAINER_ROOT.parent
sys.path.insert(0, str(TRAINER_ROOT / "src"))

from ds_covid.paths import (  # noqa: E402
    AUGMENTED_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
    PREDICTED_MASKS_DIR,
    PROCESSED_DIR,
)
from ds_covid.preprocessing import process_single_image  # noqa: E402
from ds_covid.sample_writer import write_samples  # noqa: E402
from ds_covid.splitting import sample_id  # noqa: E402

OUT_DIR = PROCESSED_DIR
STATS_FILE = OUTPUTS_DIR / "preprocess_stats.json"
MASK_SOURCES = ("dataset", "unet")


def load_params() -> dict:
    with open(PARAMS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)["preprocess"]


def list_files(split_dir: Path, classes: dict) -> tuple[list[Path], list[int]]:
    """Liste les fichiers d'un split (train ou test), sans charger d'image en mémoire."""
    paths, labels = [], []

    for class_name, label in classes.items():
        images_dir = split_dir / class_name / "images"
        if not images_dir.exists():
            print(f"[WARN] Dossier absent : {images_dir}", flush=True)
            continue

        files = sorted(images_dir.glob("*.png"))
        paths.extend(files)
        labels.extend([label] * len(files))

    return paths, labels


def list_masks(paths: list[Path], split: str, source: str) -> list[Path]:
    """Associe à chaque image son mask, du dataset ou prédit par un U-Net."""
    if source not in MASK_SOURCES:
        raise ValueError(f"Source de masks inconnue : {source} (attendu : {MASK_SOURCES})")
    if source == "dataset":
        return [p.parent.parent / "masks" / p.name for p in paths]
    return [PREDICTED_MASKS_DIR / split / p.parent.parent.name / p.name for p in paths]


def count_kept(labels: list[int], kept: list[int], classes: dict) -> dict:
    """Compte par classe les images réellement écrites."""
    kept_labels = np.array(labels)[kept]
    return {name: int(np.sum(kept_labels == label)) for name, label in classes.items()}


def write_split(
    paths: list[Path],
    mask_paths: list[Path],
    labels: list[int],
    params: dict,
    out_x_path: Path,
    out_y_path: Path,
    desc: str,
) -> list[int]:
    """Prétraite une liste de fichiers et les écrit directement sur disque (memmap),
    sans jamais garder l'ensemble des images en RAM. Une image en échec est écartée
    avec son label. Renvoie les indices (dans `paths`) des images gardées."""
    img_h, img_w = params["img_size"]
    masking = params.get("masking", False)
    cropping = params.get("cropping", False) and masking
    denoising_method = params.get("denoising_method")
    clahe_processor = (
        cv2.createCLAHE(
            clipLimit=params.get("clahe_clip_limit", 2.0),
            tileGridSize=tuple(params.get("clahe_tile_grid_size", [8, 8])),
        )
        if params.get("clahe")
        else None
    )

    def load_sample(i: int) -> tuple[np.ndarray]:
        """Prétraite l'image i, gardée en uint8 (normalisée au chargement)."""
        arr = process_single_image(
            img_path=paths[i],
            mask_path=mask_paths[i] if masking else None,
            cropping=cropping,
            denoising_method=denoising_method,
            clahe_processor=clahe_processor,
            target_size=img_w,
        )
        return (arr.reshape(img_h, img_w, 1),)

    kept = write_samples(
        [f.name for f in paths], load_sample, [out_x_path], (img_h, img_w, 1), "uint8",
        params["max_failed_ratio"], desc,
    )
    np.save(out_y_path, np.array(labels, dtype="int32")[kept])
    return kept


def main() -> None:
    params = load_params()
    print("[INFO] Prétraitement démarré", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_paths, train_labels = list_files(AUGMENTED_DIR / "train", params["classes"])
    print(f"[INFO] Train : {len(train_paths)} images", flush=True)
    kept_train = write_split(
        train_paths, list_masks(train_paths, "train", params["train_masks"]), train_labels, params,
        OUT_DIR / "X_train.npy", OUT_DIR / "y_train.npy", "Train",
    )
    np.save(OUT_DIR / "ids_train.npy", np.array([sample_id(train_paths[i]) for i in kept_train]))

    test_paths, test_labels = list_files(AUGMENTED_DIR / "test", params["classes"])
    print(f"[INFO] Test : {len(test_paths)} images", flush=True)
    kept_test = write_split(
        test_paths, list_masks(test_paths, "test", "unet"), test_labels, params,
        OUT_DIR / "X_test.npy", OUT_DIR / "y_test.npy", "Test",
    )

    stats = {
        "total": len(kept_train) + len(kept_test),
        "train": len(kept_train),
        "test":  len(kept_test),
        "failed_train": len(train_paths) - len(kept_train),
        "failed_test": len(test_paths) - len(kept_test),
        "train_per_class": count_kept(train_labels, kept_train, params["classes"]),
        "test_per_class": count_kept(test_labels, kept_test, params["classes"]),
        "img_size": params["img_size"],
        "train_masks": params["train_masks"],
        "test_masks": "unet",
    }
    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"[INFO] Train={len(kept_train)}  Test={len(kept_test)}", flush=True)
    print(f"[INFO] Sauvegardé dans {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
