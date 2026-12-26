"""Experiment — Does the horizontal flip help the classifier?

A flipped X-ray puts the heart on the wrong side. The classifier is trained with and
without the flip, with several seeds, one training per GPU at the same time. Run after
`dvc repro` (it reuses data/processed); the model of the pipeline is not touched.

Reads : data/processed/
Writes: outputs/flip_comparison.json and outputs/flip_comparison/<run>/

Finished runs are kept: after an interruption, run it again to continue.
"""
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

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

    env = isolated_env(params_file, data, outputs, CHECKPOINTS_DIR / "flip" / name)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    print(f"[INFO] {name} : démarré (GPU {gpu or 'aucun'})", flush=True)
    return run_scripts(name, [("train.py", env), ("evaluate.py", env)], data / "run.log")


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
    code = run_on_free_gpus([
        partial(train_and_evaluate, run_name(flip, seed), build_params(params, flip, seed))
        for seed in SEEDS for flip in (True, False)
    ])
    if code:
        sys.exit(code)

    result = summarize({
        seed: {"flip_on": read_scores(run_name(True, seed)), "flip_off": read_scores(run_name(False, seed))}
        for seed in SEEDS
    })
    REPORT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[INFO] Gain moyen du flip : {100 * result['mean_gain']:+.2f} point(s) de val_accuracy, "
          f"à garder : {result['keep_flip']}", flush=True)


if __name__ == "__main__":
    main()
