"""Experiment — Should the classifier be trained on the masks of the U-Net?

The API cuts the lungs with the masks of the U-Net, the pipeline trains the classifier with
those of the dataset. A U-Net draws better masks on images it has learnt than on new ones,
so the training images are cut in two halves: each half gets its masks from a U-Net trained
on the other one. The test images get theirs from the U-Net of the pipeline, as in the API.

The classifier is then trained with each source of masks, with several seeds, and always
scored with U-Net masks. Run after `dvc repro`; the models of the pipeline are not touched.

Reads : data/augmented/, data/processed/, data/models/segmentation.keras
Writes: outputs/train_masks_comparison.json and outputs/train_masks_comparison/<run>/

Finished trainings are kept: after an interruption, run it again to continue.
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml
from numpy.lib.format import open_memmap
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ds_covid.experiments import (  # noqa: E402
    isolated_env,
    run_on_free_gpus,
    run_scripts,
)
from ds_covid.mask_prediction import write_masks  # noqa: E402
from ds_covid.paths import (  # noqa: E402
    AUGMENTED_DIR,
    CHECKPOINTS_DIR,
    DATA_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
    PROCESSED_DIR,
    SEGMENTATION_DIR,
)
from ds_covid.splitting import sample_id, source_id, split_by_source  # noqa: E402

WORK_DIR = DATA_DIR / "experiments" / "train_masks"
RUNS_DIR = OUTPUTS_DIR / "train_masks_comparison"
REPORT_FILE = OUTPUTS_DIR / "train_masks_comparison.json"
UNET_MODEL, REPORT = "segmentation.keras", "evaluation_report.json"
DATASET, UNET = "dataset", "unet"
SEEDS = (42, 43, 44)
MAX_ACCURACY_LOSS = 0.01
COPY_CHUNK = 256


def split_halves(ids: list[str], seed: int) -> tuple[set[str], set[str]]:
    """Cut samples in two halves, stratified by class, variants of an image together."""
    sources = sorted({source_id(i) for i in ids})
    classes = [s.split("/", 1)[0] for s in sources]
    first, _ = train_test_split(sources, test_size=0.5, stratify=classes, random_state=seed)
    in_first = set(first)
    half = {i for i in ids if source_id(i) in in_first}
    return half, set(ids) - half


def copy_rows(source: Path, target: Path, rows: np.ndarray) -> None:
    """Copy the given rows of a .npy file, without loading it in memory."""
    array = np.load(source, mmap_mode="r")
    target.parent.mkdir(parents=True, exist_ok=True)
    copy = open_memmap(target, mode="w+", dtype=array.dtype, shape=(len(rows), *array.shape[1:]))
    for start in range(0, len(rows), COPY_CHUNK):
        copy[start:start + COPY_CHUNK] = array[rows[start:start + COPY_CHUNK]]
    copy.flush()


def link(path: Path, target: Path) -> None:
    """Point `path` to an existing folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    path.symlink_to(target.resolve(), target_is_directory=True)


def is_done(result: Path, params: dict) -> bool:
    """Tell whether a training has finished with these parameters."""
    params_file = result.parent / "params.yaml"
    return result.exists() and yaml.safe_load(params_file.read_text(encoding="utf-8")) == params


def start_run(name: str, params: dict, result: Path) -> Path:
    """Prepare the folders of a training. Returns its parameter file."""
    result.unlink(missing_ok=True)
    result.parent.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / name).mkdir(parents=True, exist_ok=True)
    params_file = result.parent / "params.yaml"
    params_file.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    print(f"[INFO] {name} : démarré", flush=True)
    return params_file


def train_unet(name: str, params: dict, half: set[str]) -> int:
    """Train a U-Net on one half of the training images, on every GPU, like the real one."""
    outputs, data = RUNS_DIR / name, WORK_DIR / name
    model = outputs / UNET_MODEL
    if is_done(model, params):
        print(f"[INFO] {name} : déjà fait", flush=True)
        return 0
    params_file = start_run(name, params, model)
    rows = np.flatnonzero(np.isin(np.load(SEGMENTATION_DIR / "ids_train.npy"), sorted(half)))
    for file in ("X_train.npy", "M_train.npy", "ids_train.npy"):
        copy_rows(SEGMENTATION_DIR / file, data / "processed/segmentation" / file, rows)
    env = isolated_env(params_file, data, outputs, CHECKPOINTS_DIR / "train_masks" / name)
    code = run_scripts(name, [("train_segmentation.py", env)], data / "run.log")
    if code == 0:
        # With the outputs, which are kept when the session ends
        partial_copy = model.with_suffix(".tmp")
        shutil.copyfile(data / "models" / UNET_MODEL, partial_copy)
        partial_copy.replace(model)
    return code


def predict_all_masks(halves: tuple[set[str], set[str]], params: dict) -> None:
    """Write data/augmented again with U-Net masks, never from a U-Net that learnt the image."""
    augmented = WORK_DIR / "unet_masks" / "augmented"
    paths = {split: [] for split in ("train", "test")}
    for split, found in paths.items():
        for name in params["preprocess"]["classes"]:
            images = augmented / split / name / "images"
            link(images, AUGMENTED_DIR / split / name / "images")
            (images.parent / "masks").mkdir(exist_ok=True)
            found.extend(sorted(images.glob("*.png")))

    first, second = halves
    jobs = [
        (RUNS_DIR / "unet-1" / UNET_MODEL, [p for p in paths["train"] if sample_id(p) in second]),
        (RUNS_DIR / "unet-2" / UNET_MODEL, [p for p in paths["train"] if sample_id(p) in first]),
        (MODELS_DIR / UNET_MODEL, paths["test"]),
    ]
    # In another process: TensorFlow only gives the GPU memory back when its process ends,
    # and the classifiers need it next.
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        for model, images in jobs:
            masks = [p.parent.parent / "masks" / p.name for p in images]
            print(f"[INFO] {len(images)} masks prédits par {model}", flush=True)
            pool.submit(
                write_masks, model, images, masks, params["preprocess"]["img_size"][0], params["segmentation"]
            ).result()


def preprocess_unet_masks() -> int:
    """Run preprocess.py on the images with U-Net masks."""
    data, outputs = WORK_DIR / "unet_masks", RUNS_DIR / "unet_masks"
    outputs.mkdir(parents=True, exist_ok=True)
    env = isolated_env(PARAMS_FILE, data, outputs, CHECKPOINTS_DIR / "train_masks" / "unet_masks")
    return run_scripts("unet_masks", [("preprocess.py", env)], data / "run.log")


def align_sources() -> int:
    """Keep the images preprocessed with both sources of masks. Returns how many are left out.

    An empty U-Net mask drops its image. With other ids, the same seed would give the two
    classifiers different validation images.
    """
    folders = {DATASET: PROCESSED_DIR, UNET: WORK_DIR / "unet_masks" / "processed"}
    ids = {source: np.load(folder / "ids_train.npy") for source, folder in folders.items()}
    common = np.intersect1d(ids[DATASET], ids[UNET])
    for source, folder in folders.items():
        rows = np.flatnonzero(np.isin(ids[source], common))
        for file in ("X_train.npy", "y_train.npy", "ids_train.npy"):
            copy_rows(folder / file, WORK_DIR / source / "processed" / file, rows)
    aligned = [np.load(WORK_DIR / source / "processed/ids_train.npy") for source in folders]
    if not np.array_equal(*aligned):
        raise RuntimeError("Les images des deux sources de masks ne sont pas dans le même ordre")
    return len(np.union1d(ids[DATASET], ids[UNET])) - len(common)


def write_validation(seed: int, val_split: float) -> None:
    """Store the validation images of a seed, with U-Net masks, where evaluate.py reads the test."""
    processed = WORK_DIR / UNET / "processed"
    _, rows = split_by_source(np.load(processed / "ids_train.npy"), val_split, seed)
    for name in ("X", "y"):
        copy_rows(processed / f"{name}_train.npy", WORK_DIR / f"val-{seed}" / f"{name}_test.npy", rows)


def run_name(source: str, seed: int) -> str:
    """Name of the folder of a classifier."""
    return f"masks-{source}_seed-{seed}"


def build_params(params: dict, seed: int) -> dict:
    """Change only the seeds. The test set, already written, stays the same."""
    return params | {
        "augment": params["augment"] | {"random_seed": seed},
        "preprocess": params["preprocess"] | {"random_seed": seed},
    }


def train_classifier(source: str, seed: int, params: dict, gpu: str) -> int:
    """Train a classifier with one source of masks, then score it with U-Net masks."""
    name = run_name(source, seed)
    outputs, data = RUNS_DIR / name, WORK_DIR / name
    scores = outputs / "scores.json"
    params = build_params(params, seed)
    if is_done(scores, params):
        print(f"[INFO] {name} : déjà fait", flush=True)
        return 0
    params_file = start_run(name, params, scores)
    link(data / "processed", WORK_DIR / source / "processed")
    (data / "models").mkdir(exist_ok=True)
    checkpoints = CHECKPOINTS_DIR / "train_masks" / name
    gpu_env = {"CUDA_VISIBLE_DEVICES": gpu}
    steps = [("train.py", isolated_env(params_file, data, outputs, checkpoints) | gpu_env)]
    test_sets = {"val": WORK_DIR / f"val-{seed}", "test": WORK_DIR / "unet_masks" / "processed"}
    for split, images in test_sets.items():
        link(data / split / "processed", images)
        link(data / split / "models", data / "models")
        env = isolated_env(params_file, data / split, outputs / split, checkpoints)
        steps.append(("evaluate.py", env | gpu_env))
    code = run_scripts(name, steps, data / "run.log")
    if code == 0:
        # Written last: its presence means that the run is complete
        content = {split: read_scores(outputs / split / REPORT) for split in test_sets}
        content["epochs"] = json.loads((outputs / "metrics.json").read_text(encoding="utf-8"))["epochs"]
        scores.write_text(json.dumps(content, indent=2), encoding="utf-8")
    return code


def read_scores(report_file: Path) -> dict:
    """Keep the scores of interest of an evaluation report."""
    evaluation = json.loads(report_file.read_text(encoding="utf-8"))
    covid = evaluation["report"]["COVID"]
    return {
        "accuracy": evaluation["accuracy"],
        "macro_f1": evaluation["report"]["macro avg"]["f1-score"],
        "covid_recall": covid["recall"],
        "covid_precision": covid["precision"],
    }


def summarize(scores: dict[int, dict[str, dict]]) -> dict:
    """Compare both sources seed by seed. Validation decides, the test is only reported."""
    gains = {
        split: {
            metric: [s[UNET][split][metric] - s[DATASET][split][metric] for s in scores.values()]
            for metric in ("covid_recall", "accuracy")
        }
        for split in ("val", "test")
    }
    val = gains["val"]
    return {
        "per_seed": scores,
        "gains_of_unet_masks": gains,
        "adopt_unet_masks": all(gain > 0 for gain in val["covid_recall"])
        and float(np.mean(val["accuracy"])) >= -MAX_ACCURACY_LOSS,
    }


def stop_on_failure(code: int) -> None:
    """End the experiment with the code of a script that did not finish."""
    if code:
        sys.exit(code)


def main(seeds: tuple[int, ...] = SEEDS) -> None:
    """Train both U-Nets, predict the masks, train the classifiers, write the comparison."""
    params = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    ids = [
        sample_id(path) for name in params["preprocess"]["classes"]
        for path in sorted((AUGMENTED_DIR / "train" / name / "images").glob("*.png"))
    ]
    halves = split_halves(ids, params["preprocess"]["random_seed"])
    for number, half in enumerate(halves, start=1):
        stop_on_failure(train_unet(f"unet-{number}", params, half))

    predict_all_masks(halves, params)
    stop_on_failure(preprocess_unet_masks())
    left_out = align_sources()
    print(f"[INFO] Images d'entraînement écartées des deux côtés : {left_out}", flush=True)
    for seed in seeds:
        write_validation(seed, params["train"]["val_split"])

    stop_on_failure(run_on_free_gpus([
        partial(train_classifier, source, seed, params) for seed in seeds for source in (DATASET, UNET)
    ]))

    result = summarize({
        seed: {
            source: json.loads((RUNS_DIR / run_name(source, seed) / "scores.json").read_text(encoding="utf-8"))
            for source in (DATASET, UNET)
        }
        for seed in seeds
    })
    REPORT_FILE.write_text(json.dumps(result | {"left_out_images": left_out}, indent=2), encoding="utf-8")
    for split, gains in result["gains_of_unet_masks"].items():
        print(f"[INFO] Gain moyen des masks du U-Net ({split}) : "
              f"{100 * np.mean(gains['covid_recall']):+.2f} point(s) de rappel COVID, "
              f"{100 * np.mean(gains['accuracy']):+.2f} d'accuracy", flush=True)
    print(f"[INFO] Méthode à adopter : {result['adopt_unet_masks']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    main(tuple(parser.parse_args().seeds))
