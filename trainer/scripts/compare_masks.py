"""Stage DVC — Le classifieur est-il moins bon avec les masks du U-Net ?

Il est entraîné avec les masks du dataset, mais l'API n'en a pas et utilise ceux du U-Net.
On évalue le même classifieur sur les mêmes images de test avec les deux sources.

Lit  : data/augmented/test + data/models/{classification,segmentation}.keras
Écrit: outputs/mask_comparison.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import yaml
from scipy.stats import binomtest
from sklearn.metrics import f1_score, recall_score

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ds_covid.normalization import to_classifier_input, to_unet_input  # noqa: E402
from ds_covid.paths import (  # noqa: E402
    AUGMENTED_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
)
from ds_covid.preprocessing import apply_pipeline  # noqa: E402
from ds_covid.segmentation import clean_mask, collect_pairs  # noqa: E402

REPORT_FILE = OUTPUTS_DIR / "mask_comparison.json"
BATCH_SIZE = 32
FAILED = -1  # aucun poumon dans le mask : l'API répondrait par une erreur


def predict_masks(unet, images: list[np.ndarray], img_size: int, seg_params: dict) -> list[np.ndarray]:
    """Prédit les masks comme le fait segmentation-service (predict_lung_mask)."""
    resized = [cv2.resize(i, (img_size, img_size), interpolation=cv2.INTER_LINEAR) for i in images]
    predictions = unet.predict(to_unet_input(np.stack(resized)[..., None]), verbose=0)
    masks = []
    for image, prediction in zip(images, predictions, strict=True):
        mask = clean_mask(
            (prediction[:, :, 0] > 0.5).astype(np.uint8) * 255,
            n_components=seg_params["clean_mask_components"],
            closing_kernel_size=seg_params["clean_mask_closing_kernel"],
        )
        masks.append(cv2.resize(mask, image.shape[::-1], interpolation=cv2.INTER_NEAREST))
    return masks


def classify(classifier, images: list[np.ndarray], masks: list[np.ndarray], prep: dict) -> np.ndarray:
    """Prétraite puis classe chaque image ; FAILED si le mask ne laisse aucun poumon."""
    clahe = (
        cv2.createCLAHE(prep["clahe_clip_limit"], tuple(prep["clahe_tile_grid_size"]))
        if prep["clahe"] else None
    )
    labels = np.full(len(images), FAILED)
    inputs, positions = [], []
    for i, (image, mask) in enumerate(zip(images, masks, strict=True)):
        try:
            inputs.append(apply_pipeline(
                image, mask, prep["cropping"], prep["denoising_method"], clahe, prep["img_size"][0]
            ))
            positions.append(i)
        except ValueError:
            continue
    if inputs:
        batch = to_classifier_input(np.stack(inputs)[..., None])
        labels[positions] = classifier.predict(batch, verbose=0).argmax(axis=1)
    return labels


def summarize(truth: np.ndarray, predicted: np.ndarray, classes: dict) -> dict:
    """Scores d'une source de masks ; une image en échec compte comme une erreur."""
    labels = list(classes.values())
    recalls = recall_score(truth, predicted, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(np.mean(truth == predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
        "recall": dict(zip(classes, recalls.tolist(), strict=True)),
        "failed_images": int(np.sum(predicted == FAILED)),
    }


def mcnemar(truth: np.ndarray, dataset: np.ndarray, unet: np.ndarray) -> dict:
    """Test apparié exact : seules comptent les images reconnues avec une source et pas l'autre."""
    only_dataset = int(np.sum((dataset == truth) & (unet != truth)))
    only_unet = int(np.sum((unet == truth) & (dataset != truth)))
    discordant = only_dataset + only_unet
    return {
        "correct_only_with_dataset_masks": only_dataset,
        "correct_only_with_unet_masks": only_unet,
        "mcnemar_p_value": float(binomtest(only_dataset, discordant).pvalue) if discordant else 1.0,
    }


def compare_recalls(truth: np.ndarray, dataset: np.ndarray, unet: np.ndarray, classes: dict) -> dict:
    """Le même test, restreint aux images de chaque classe : il porte alors sur le rappel."""
    tests = {}
    for name, label in classes.items():
        only = truth == label
        gap = np.mean(dataset[only] == label) - np.mean(unet[only] == label)
        tests[name] = {"gap": float(gap), **mcnemar(truth[only], dataset[only], unet[only])}
    return tests


def compare(truth: np.ndarray, dataset: np.ndarray, unet: np.ndarray, classes: dict) -> dict:
    """Compare les deux sources sur les mêmes images, au total puis classe par classe."""
    scores = {
        "dataset_masks": summarize(truth, dataset, classes),
        "unet_masks": summarize(truth, unet, classes),
    }
    return {
        "n_test": len(truth),
        **scores,
        "accuracy_gap": scores["dataset_masks"]["accuracy"] - scores["unet_masks"]["accuracy"],
        "different_predictions": int(np.sum(dataset != unet)),
        **mcnemar(truth, dataset, unet),
        "recall_tests": compare_recalls(truth, dataset, unet, classes),
    }


def main() -> None:
    params = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    prep, seg_params = params["preprocess"], params["segmentation"]
    classes = prep["classes"]
    classifier = tf.keras.models.load_model(MODELS_DIR / "classification.keras", compile=False)
    unet = tf.keras.models.load_model(MODELS_DIR / "segmentation.keras", compile=False)

    image_paths, mask_paths = collect_pairs(AUGMENTED_DIR / "test", classes)
    truth = np.array([classes[p.parent.parent.name] for p in image_paths])
    print(f"[INFO] Comparaison des masks sur {len(truth)} images", flush=True)

    with_dataset, with_unet = [], []
    for start in range(0, len(truth), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in image_paths[batch]]
        masks = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in mask_paths[batch]]
        with_dataset.append(classify(classifier, images, masks, prep))
        predicted_masks = predict_masks(unet, images, prep["img_size"][0], seg_params)
        with_unet.append(classify(classifier, images, predicted_masks, prep))

    result = compare(truth, np.concatenate(with_dataset), np.concatenate(with_unet), classes)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[INFO] Accuracy : masks dataset={result['dataset_masks']['accuracy']:.4f}  "
        f"masks U-Net={result['unet_masks']['accuracy']:.4f}  p={result['mcnemar_p_value']:.3g}",
        flush=True,
    )
    for name, test in result["recall_tests"].items():
        print(
            f"[INFO] Rappel {name} : écart={test['gap']:+.4f}  p={test['mcnemar_p_value']:.3g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
