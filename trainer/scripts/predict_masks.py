"""Stage DVC — Masks prédits par les U-Nets, pour l'entraînement et le test du classifieur.

- Entraînement : chaque image reçoit son mask du U-Net auxiliaire qui ne l'a pas apprise
  (celui de l'autre moitié). Ignoré si preprocess.train_masks vaut "dataset".
- Test : masks du U-Net final, qui n'a jamais vu ces images, comme dans l'API.

Lit  : data/augmented/{train,test} + data/models/{mask_unet_1,mask_unet_2,segmentation}.keras
Écrit: data/predicted_masks/{train,test}/{classe}/{image}.png
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ds_covid.mask_prediction import write_masks  # noqa: E402
from ds_covid.paths import (  # noqa: E402
    AUGMENTED_DIR,
    MODELS_DIR,
    PARAMS_FILE,
    PREDICTED_MASKS_DIR,
    SEGMENTATION_DIR,
)
from ds_covid.splitting import sample_id, split_halves  # noqa: E402


def list_images(split: str, classes: dict) -> list[Path]:
    """Liste les images d'un split, toutes classes confondues."""
    return [
        path for name in classes
        for path in sorted((AUGMENTED_DIR / split / name / "images").glob("*.png"))
    ]


def group_by_unet(images: list[Path], learnt_ids: np.ndarray, seed: int) -> dict[int, list[Path]]:
    """Associe à chaque U-Net auxiliaire les images qu'il n'a pas apprises.

    `learnt_ids` doit être la liste utilisée par train_segmentation.py : les moitiés en
    dépendent. Une image absente de cette liste n'a été apprise par aucun des deux.
    """
    half_of = dict(zip(learnt_ids.tolist(), split_halves(learnt_ids, seed).tolist(), strict=True))
    groups: dict[int, list[Path]] = {1: [], 2: []}
    for image in images:
        groups[1 if half_of.get(sample_id(image)) == 2 else 2].append(image)
    return groups


def main() -> None:
    """Prédit les masks d'entraînement (si demandés) puis ceux du test."""
    params = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    prep = params["preprocess"]
    # Mêmes masks à chaque exécution : après une interruption, le classifieur reprend au lieu
    # de repartir de zéro à cause de données différentes.
    tf.keras.utils.set_random_seed(prep["random_seed"])
    tf.config.experimental.enable_op_determinism()

    jobs = [("test", "segmentation.keras", list_images("test", prep["classes"]))]
    if prep["train_masks"] == "unet":
        groups = group_by_unet(
            list_images("train", prep["classes"]),
            np.load(SEGMENTATION_DIR / "ids_train.npy"), prep["random_seed"],
        )
        jobs += [("train", f"mask_unet_{half}.keras", images) for half, images in groups.items()]

    if PREDICTED_MASKS_DIR.exists():
        shutil.rmtree(PREDICTED_MASKS_DIR)
    for split, model, images in jobs:
        print(f"[INFO] {split} : {len(images)} masks prédits par {model}", flush=True)
        masks = [PREDICTED_MASKS_DIR / split / p.parent.parent.name / p.name for p in images]
        for folder in {m.parent for m in masks}:
            folder.mkdir(parents=True, exist_ok=True)
        write_masks(MODELS_DIR / model, images, masks, prep["img_size"][0], params["segmentation"])


if __name__ == "__main__":
    main()
