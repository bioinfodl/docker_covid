"""Experiment — Does the horizontal flip help the classifier?

A flipped X-ray puts the heart on the wrong side. The classifier is trained with and
without the flip, with several seeds, one training per GPU at the same time. Run after
`dvc repro` (it reuses data/processed); the model of the pipeline is not touched.

Reads : data/processed/
Writes: outputs/flip_comparison.json and outputs/flip_comparison/<run>/

Finished runs are kept: after an interruption, run it again to continue.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import yaml

SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS_DIR.parent / "src"))

from ds_covid.paths import (  # noqa: E402
    CHECKPOINTS_DIR,
    DATA_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
    PROCESSED_DIR,
)

RUNS_DIR = OUTPUTS_DIR / "flip_comparison"
REPORT_FILE = OUTPUTS_DIR / "flip_comparison.json"
SEEDS = (42, 43, 44)


def run_name(flip: bool, seed: int) -> str:
    """Name of the folder of a run."""
    return f"flip-{'on' if flip else 'off'}_seed-{seed}"


def build_params(params: dict, flip: bool, seed: int) -> dict:
    """Change only the flip and the seeds. The test set, already written, stays the same."""
    return params | {
        "train": params["train"] | {"flip_horizontal": flip},
        "augment": params["augment"] | {"random_seed": seed},
        "preprocess": params["preprocess"] | {"random_seed": seed},
    }


def list_gpus() -> list[str]:
    """Return GPU numbers, or one empty value (CPU) without a GPU."""
    try:
        found = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return [""]
    return [str(i) for i, _ in enumerate(found.splitlines())] or [""]


def train_and_evaluate(name: str, params: dict, gpu: str) -> int:
    """Run train.py then evaluate.py in separate folders. Returns the exit code."""
    outputs, data = RUNS_DIR / name, DATA_DIR / "experiments" / name
    params_text = yaml.safe_dump(params, sort_keys=False)
    params_file = outputs / "params.yaml"
    if (outputs / "evaluation_report.json").exists() and params_file.read_text(encoding="utf-8") == params_text:
        print(f"[INFO] {name} : déjà fait", flush=True)
        return 0
    outputs.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    params_file.write_text(params_text, encoding="utf-8")
    (outputs / "evaluation_report.json").unlink(missing_ok=True)
    if not (data / "processed").exists():
        (data / "processed").symlink_to(PROCESSED_DIR.resolve())

    # Tracked locally only: experiments must not register models on the shared MLflow server.
    # Emptied, not removed: train.py would read the missing ones from .env.
    env = os.environ | {
        "DAGSHUB_MLFLOW_TRACKING_URI": "",
        "DAGSHUB_USERNAME": "",
        "DAGSHUB_TOKEN": "",
        "DS_COVID_PARAMS_FILE": str(params_file),
        "DS_COVID_DATA_DIR": str(data),
        "DS_COVID_OUTPUTS_DIR": str(outputs),
        "DS_COVID_CHECKPOINTS_DIR": str(CHECKPOINTS_DIR / "flip" / name),
        "MLFLOW_TRACKING_URI": f"sqlite:///{data / 'mlflow.db'}",
        "CUDA_VISIBLE_DEVICES": gpu,
    }
    print(f"[INFO] {name} : démarré (GPU {gpu or 'aucun'})", flush=True)
    log_file = data / "run.log"
    with open(log_file, "a", encoding="utf-8") as log:
        for script in ("train.py", "evaluate.py"):
            code = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / script)],
                env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
            ).returncode
            if code != 0:
                print(f"[WARN] {name} : {script} arrêté (code {code}), journal : {log_file}", flush=True)
                return code
    print(f"[INFO] {name} : terminé", flush=True)
    return 0


def read_scores(name: str) -> dict:
    """Validation accuracy decides; the test scores are only reported."""
    metrics = json.loads((RUNS_DIR / name / "metrics.json").read_text(encoding="utf-8"))
    evaluation = json.loads((RUNS_DIR / name / "evaluation_report.json").read_text(encoding="utf-8"))
    return {
        "val_accuracy": metrics["val_accuracy"],
        "epochs": metrics["epochs"],
        "test_accuracy": evaluation["accuracy"],
        "test_macro_f1": evaluation["report"]["macro avg"]["f1-score"],
        "test_covid_recall": evaluation["report"]["COVID"]["recall"],
    }


def summarize(scores: dict[int, dict[str, dict]]) -> dict:
    """Compare both settings seed by seed: with the same seed, they share the validation set."""
    gains = [s["flip_on"]["val_accuracy"] - s["flip_off"]["val_accuracy"] for s in scores.values()]
    return {
        "per_seed": scores,
        "val_accuracy_gain_of_flip": gains,
        "mean_gain": float(np.mean(gains)),
        "keep_flip": all(gain > 0 for gain in gains),
    }


def main() -> None:
    """Train every run, one per GPU, then write the comparison."""
    params = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    gpus = list_gpus()
    free_gpus: Queue[str] = Queue()
    for gpu in gpus:
        free_gpus.put(gpu)

    def run(setting: tuple[int, bool]) -> int:
        """Wait for a free GPU, then train."""
        seed, flip = setting
        gpu = free_gpus.get()
        try:
            return train_and_evaluate(run_name(flip, seed), build_params(params, flip, seed), gpu)
        finally:
            free_gpus.put(gpu)

    with ThreadPoolExecutor(len(gpus)) as pool:
        codes = list(pool.map(run, [(seed, flip) for seed in SEEDS for flip in (True, False)]))
    if any(codes):
        sys.exit(max(codes))

    result = summarize({
        seed: {"flip_on": read_scores(run_name(True, seed)), "flip_off": read_scores(run_name(False, seed))}
        for seed in SEEDS
    })
    REPORT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[INFO] Gain moyen du flip : {100 * result['mean_gain']:+.2f} point(s) de val_accuracy, "
          f"à garder : {result['keep_flip']}", flush=True)


if __name__ == "__main__":
    main()
