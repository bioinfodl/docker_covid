"""Experiment — Should the classifier be trained on the masks of the U-Net?

The API cuts the lungs with the masks of the U-Net. The classifier is trained with each
source of training masks (dataset, or auxiliary U-Nets), with several seeds. Every
classifier is tested with U-Net masks, as in the API.

Run after `dvc repro` with preprocess.train_masks: unet, whose predicted masks are reused.
The models of the pipeline are not touched.

Reads : data/augmented/, data/predicted_masks/
Writes: outputs/train_masks_comparison.json and outputs/train_masks_comparison/<run>/

Finished trainings are kept: after an interruption, run it again to continue.
"""
import argparse
import json
import shutil
import sys
from functools import partial
from pathlib import Path

import numpy as np
import yaml
from numpy.lib.format import open_memmap

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ds_covid.experiments import (  # noqa: E402
    isolated_env,
    run_on_free_gpus,
    run_scripts,
)
from ds_covid.paths import (  # noqa: E402
    AUGMENTED_DIR,
    CHECKPOINTS_DIR,
    DATA_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
    PREDICTED_MASKS_DIR,
)
from ds_covid.splitting import split_by_source  # noqa: E402

WORK_DIR = DATA_DIR / "experiments" / "train_masks"
RUNS_DIR = OUTPUTS_DIR / "train_masks_comparison"
REPORT_FILE = OUTPUTS_DIR / "train_masks_comparison.json"
REPORT = "evaluation_report.json"
DATASET, UNET = "dataset", "unet"
SEEDS = (42, 43, 44)
MAX_ACCURACY_LOSS = 0.01
COPY_CHUNK = 256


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


def preprocess_source(source: str, params: dict) -> int:
    """Run preprocess.py with one source of training masks. The test always gets U-Net masks."""
    name = f"preprocess-{source}"
    outputs, data = RUNS_DIR / name, WORK_DIR / name
    params = params | {"preprocess": params["preprocess"] | {"train_masks": source}}
    params_file = start_run(name, params, outputs / "preprocess_stats.json")
    link(data / "augmented", AUGMENTED_DIR)
    link(data / "predicted_masks", PREDICTED_MASKS_DIR)
    env = isolated_env(params_file, data, outputs, CHECKPOINTS_DIR / "train_masks" / name)
    return run_scripts(name, [("preprocess.py", env)], data / "run.log")


def align_sources() -> int:
    """Keep the images preprocessed with both sources of masks. Returns how many are left out.

    An empty U-Net mask drops its image. With other ids, the same seed would give the two
    classifiers different validation images.
    """
    folders = {source: WORK_DIR / f"preprocess-{source}" / "processed" for source in (DATASET, UNET)}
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
    test_sets = {"val": WORK_DIR / f"val-{seed}", "test": WORK_DIR / "preprocess-unet" / "processed"}
    for split, images in test_sets.items():
        link(data / split / "processed", images)
        link(data / split / "models", data / "models")
        env = isolated_env(params_file, data / split, outputs / split, checkpoints)
        steps.append(("evaluate.py", env | gpu_env))
    code = run_scripts(name, steps, data / "run.log")
    if code == 0:
        # With the outputs, which are kept when the session ends
        shutil.copyfile(data / "models/classification.keras", outputs / "classification.keras")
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
    """Preprocess with both sources of training masks, train the classifiers, compare them."""
    params = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    if params["preprocess"]["train_masks"] != UNET:
        sys.exit("[ERREUR] Lancer d'abord dvc repro avec preprocess.train_masks: unet")
    for source in (DATASET, UNET):
        stop_on_failure(preprocess_source(source, params))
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
