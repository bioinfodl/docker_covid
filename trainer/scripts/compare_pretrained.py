"""Experiment — Does a pretrained InceptionV3 beat the small CNN?

Both classifiers are trained with several seeds on the images of the pipeline: same training
masks (auxiliary U-Nets), same test masks (final U-Net, as in the API), same augmentation.
One training per GPU at the same time.

Run after `dvc repro` with preprocess.train_masks: unet. The models of the pipeline are not
touched.

Reads : data/processed/
Writes: outputs/pretrained_comparison.json and outputs/pretrained_comparison/<run>/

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

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))  # compare_train_masks

from compare_train_masks import (  # noqa: E402
    copy_rows,
    is_done,
    link,
    read_scores,
    stop_on_failure,
)
from ds_covid.experiments import (  # noqa: E402
    isolated_env,
    run_on_free_gpus,
    run_scripts,
)
from ds_covid.paths import (  # noqa: E402
    CHECKPOINTS_DIR,
    DATA_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
    PROCESSED_DIR,
)
from ds_covid.splitting import split_by_source  # noqa: E402

WORK_DIR = DATA_DIR / "experiments" / "pretrained"
RUNS_DIR = OUTPUTS_DIR / "pretrained_comparison"
REPORT_FILE = OUTPUTS_DIR / "pretrained_comparison.json"
CNN, INCEPTION = "cnn", "inception_v3"
SEEDS = (42, 43, 44)
MIN_F1_GAIN = 0.01  # what a network 50 times bigger must bring


def run_name(architecture: str, seed: int) -> str:
    """Name of the folder of a classifier."""
    return f"{architecture}_seed-{seed}"


def build_params(params: dict, architecture: str, seed: int) -> dict:
    """Change only the architecture and the seeds. The test set, already written, stays the same."""
    return params | {
        "train": params["train"] | {"architecture": architecture},
        "augment": params["augment"] | {"random_seed": seed},
        "preprocess": params["preprocess"] | {"random_seed": seed},
    }


def write_validation(seed: int, val_split: float) -> None:
    """Store the validation images of a seed where evaluate.py reads the test."""
    _, rows = split_by_source(np.load(PROCESSED_DIR / "ids_train.npy"), val_split, seed)
    for name in ("X", "y"):
        copy_rows(PROCESSED_DIR / f"{name}_train.npy", WORK_DIR / f"val-{seed}" / f"{name}_test.npy", rows)


def train_classifier(architecture: str, seed: int, params: dict, gpu: str) -> int:
    """Train a classifier, then score it on the validation and the test. Returns the exit code."""
    name = run_name(architecture, seed)
    outputs, data = RUNS_DIR / name, WORK_DIR / name
    scores = outputs / "scores.json"
    params = build_params(params, architecture, seed)
    if is_done(scores, params):
        print(f"[INFO] {name} : déjà fait", flush=True)
        return 0
    scores.unlink(missing_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    (data / "models").mkdir(parents=True, exist_ok=True)
    params_file = outputs / "params.yaml"
    params_file.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    print(f"[INFO] {name} : démarré (GPU {gpu or 'aucun'})", flush=True)

    link(data / "processed", PROCESSED_DIR)
    checkpoints = CHECKPOINTS_DIR / "pretrained" / name
    gpu_env = {"CUDA_VISIBLE_DEVICES": gpu}
    steps = [("train.py", isolated_env(params_file, data, outputs, checkpoints) | gpu_env)]
    image_sets = {"val": WORK_DIR / f"val-{seed}", "test": PROCESSED_DIR}
    for split, images in image_sets.items():
        link(data / split / "processed", images)
        link(data / split / "models", data / "models")
        env = isolated_env(params_file, data / split, outputs / split, checkpoints)
        steps.append(("evaluate.py", env | gpu_env))
    code = run_scripts(name, steps, data / "run.log")
    if code == 0:
        # With the outputs, which are kept when the session ends
        shutil.copyfile(data / "models/classification.keras", outputs / "classification.keras")
        # Written last: its presence means that the run is complete
        content = {split: read_scores(outputs / split / "evaluation_report.json") for split in image_sets}
        content["epochs"] = json.loads((outputs / "metrics.json").read_text(encoding="utf-8"))["epochs"]
        scores.write_text(json.dumps(content, indent=2), encoding="utf-8")
    return code


def summarize(scores: dict[int, dict[str, dict]]) -> dict:
    """Compare both classifiers seed by seed. Validation decides, the test is only reported."""
    gains = {
        split: {
            metric: [s[INCEPTION][split][metric] - s[CNN][split][metric] for s in scores.values()]
            for metric in ("macro_f1", "covid_recall", "covid_precision", "accuracy")
        }
        for split in ("val", "test")
    }
    val = gains["val"]
    return {
        "per_seed": scores,
        "gains_of_inception": gains,
        "adopt_inception": all(gain > 0 for gain in val["macro_f1"])
        and float(np.mean(val["macro_f1"])) >= MIN_F1_GAIN
        and float(np.mean(val["covid_recall"])) >= 0,
    }


def main(seeds: tuple[int, ...] = SEEDS) -> None:
    """Train both classifiers with every seed, then compare them."""
    params = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    if params["preprocess"]["train_masks"] != "unet":
        sys.exit("[ERREUR] Lancer d'abord dvc repro avec preprocess.train_masks: unet")
    for seed in seeds:
        write_validation(seed, params["train"]["val_split"])

    # Seed by seed, so that an interrupted experiment leaves complete pairs
    stop_on_failure(run_on_free_gpus([
        partial(train_classifier, architecture, seed, params)
        for seed in seeds for architecture in (CNN, INCEPTION)
    ]))

    result = summarize({
        seed: {
            architecture: json.loads(
                (RUNS_DIR / run_name(architecture, seed) / "scores.json").read_text(encoding="utf-8")
            )
            for architecture in (CNN, INCEPTION)
        }
        for seed in seeds
    })
    REPORT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for split, gains in result["gains_of_inception"].items():
        print(f"[INFO] Gain moyen d'InceptionV3 ({split}) : "
              f"{100 * np.mean(gains['macro_f1']):+.2f} point(s) de F1 macro, "
              f"{100 * np.mean(gains['covid_recall']):+.2f} de rappel COVID", flush=True)
    print(f"[INFO] InceptionV3 à adopter : {result['adopt_inception']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    main(tuple(parser.parse_args().seeds))
