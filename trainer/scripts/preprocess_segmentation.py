"""Stage DVC — Prétraitement des paires (image, mask) pour l'entraînement du U-Net.

Lit  : data/augmented/{train,test}/{classe}/{images,masks}/  (même sortie que le
       stage `augment` utilisé par le pipeline de classification — la segmentation
       réutilise donc directement les mêmes paires image/mask, déjà augmentées et
       splittées train/test)
Écrit: data/processed/segmentation/{X,M}_{train,test}.npy + ids_train.npy

Contrairement à ds_covid.preprocessing.process_single_image (pipeline classification),
on ne masque/crop/CLAHE PAS l'image ici : le mask est la cible à prédire, pas une
entrée du preprocessing.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

TRAINER_ROOT = Path(__file__).parent.parent
REPO_ROOT = TRAINER_ROOT.parent
sys.path.insert(0, str(TRAINER_ROOT / "src"))

from ds_covid.sample_writer import write_samples  # noqa: E402
from ds_covid.segmentation import collect_pairs, load_pair  # noqa: E402
from ds_covid.splitting import sample_id  # noqa: E402

PARAMS_FILE = REPO_ROOT / "params.yaml"
AUGMENTED_DIR = REPO_ROOT / "data" / "augmented"
OUT_DIR = REPO_ROOT / "data" / "processed" / "segmentation"
STATS_FILE = REPO_ROOT / "outputs" / "preprocess_segmentation_stats.json"


def load_params() -> dict:
    with open(PARAMS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)["preprocess"]


def write_split(
    img_paths, mask_paths, params: dict, out_x_path: Path, out_m_path: Path, desc: str
) -> list[int]:
    """Prétraite une liste de paires et les écrit directement sur disque (memmap),
    sans jamais garder l'ensemble des images en RAM (même contrainte que preprocess.py).
    Une paire en échec est écartée. Renvoie les indices des paires gardées."""
    img_size = params["img_size"][0]
    return write_samples(
        [f.name for f in img_paths], lambda i: load_pair(img_paths[i], mask_paths[i], img_size),
        [out_x_path, out_m_path], (img_size, img_size, 1), "float32",
        params["max_failed_ratio"], desc,
    )


def main() -> None:
    params = load_params()
    img_h, img_w = params["img_size"]
    assert img_h == img_w, "Le U-Net attend des images carrées"

    print("[INFO] Prétraitement segmentation démarré", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stats = {}
    for split in ("train", "test"):
        img_paths, mask_paths = collect_pairs(AUGMENTED_DIR / split, params["classes"])
        print(f"[INFO] {split} : {len(img_paths)} paires image/mask", flush=True)
        kept = write_split(
            img_paths, mask_paths, params,
            OUT_DIR / f"X_{split}.npy", OUT_DIR / f"M_{split}.npy", split.capitalize(),
        )
        if split == "train":
            np.save(OUT_DIR / "ids_train.npy", np.array([sample_id(img_paths[i]) for i in kept]))
        stats[split] = len(kept)
        stats[f"failed_{split}"] = len(img_paths) - len(kept)

    stats["img_size"] = params["img_size"]
    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"[INFO] Train={stats['train']}  Test={stats['test']}", flush=True)
    print(f"[INFO] Sauvegardé dans {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
