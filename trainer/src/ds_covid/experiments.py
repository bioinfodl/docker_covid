"""Runs the scripts of the pipeline with other settings, without touching its results."""

import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def list_gpus() -> list[str]:
    """Return GPU numbers, or one empty value (CPU) without a GPU."""
    try:
        found = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return [""]
    return [str(i) for i, _ in enumerate(found.splitlines())] or [""]


def isolated_env(params_file: Path, data: Path, outputs: Path, checkpoints: Path) -> dict[str, str]:
    """Environment of a script that reads and writes in the given folders.

    Tracked locally only: experiments must not register models on the shared MLflow server.
    Emptied, not removed: the scripts would read the missing ones from .env.
    """
    return os.environ | {
        "DAGSHUB_MLFLOW_TRACKING_URI": "",
        "DAGSHUB_USERNAME": "",
        "DAGSHUB_TOKEN": "",
        "DS_COVID_PARAMS_FILE": str(params_file),
        "DS_COVID_DATA_DIR": str(data),
        "DS_COVID_OUTPUTS_DIR": str(outputs),
        "DS_COVID_CHECKPOINTS_DIR": str(checkpoints),
        "MLFLOW_TRACKING_URI": f"sqlite:///{data / 'mlflow.db'}",
    }


def run_scripts(name: str, steps: Sequence[tuple[str, dict[str, str]]], log_file: Path) -> int:
    """Run (script, environment) steps in order, up to the first failure. Returns its exit code."""
    with open(log_file, "a", encoding="utf-8") as log:
        for script, env in steps:
            code = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / script)],
                env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
            ).returncode
            if code != 0:
                print(f"[WARN] {name} : {script} arrêté (code {code}), journal : {log_file}", flush=True)
                return code
    print(f"[INFO] {name} : terminé", flush=True)
    return 0


def run_on_free_gpus(jobs: Sequence[Callable[[str], int]]) -> int:
    """Run one job per GPU at a time. Each gets its GPU number; returns 0 or a failure code."""
    gpus = list_gpus()
    free_gpus: Queue[str] = Queue()
    for gpu in gpus:
        free_gpus.put(gpu)

    def run(job: Callable[[str], int]) -> int:
        """Wait for a free GPU, then start the job."""
        gpu = free_gpus.get()
        try:
            return job(gpu)
        finally:
            free_gpus.put(gpu)

    with ThreadPoolExecutor(len(gpus)) as pool:
        codes = list(pool.map(run, jobs))
    # A killed script has a negative code: a plain max() would hide it behind a success
    return max((code for code in codes if code), default=0)
