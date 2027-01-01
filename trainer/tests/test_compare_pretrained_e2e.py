"""Comparison of the CNN with InceptionV3: real (tiny) trainings on CPU, interrupted then resumed."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from ds_covid.experiments import isolated_env

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "trainer/scripts/compare_pretrained.py"
SIZE = 75  # the smallest image InceptionV3 accepts
MAX_RUNS = 6


@pytest.fixture(scope="module")
def workspace(tmp_path_factory) -> Path:
    """Arrays as written by preprocess.py, and small parameters."""
    root = tmp_path_factory.mktemp("pretrained")
    processed = root / "data/processed"
    processed.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, per_class in (("train", 10), ("test", 3)):
        y = np.repeat(np.arange(4), per_class)
        x = rng.integers(0, 60, (len(y), SIZE, SIZE, 1)) + 50 * y[:, None, None, None]
        np.save(processed / f"X_{split}.npy", x.astype("uint8"))
        np.save(processed / f"y_{split}.npy", y)
    np.save(processed / "ids_train.npy", np.array([f"class{i // 10}/image-{i}" for i in range(40)]))
    params = yaml.safe_load((REPO_ROOT / "params.yaml").read_text(encoding="utf-8"))
    params["preprocess"]["img_size"] = [SIZE, SIZE]
    params["train"] |= {"epochs": 2, "batch_size": 8, "views_per_epoch": 1}
    params["train"]["pretrained"] |= {"weights": None, "head_epochs": 2}
    (root / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    return root


def test_both_classifiers_are_trained_resumed_and_scored(workspace):
    env = isolated_env(
        workspace / "params.yaml", workspace / "data", workspace / "outputs", workspace / "checkpoints"
    ) | {"CUDA_VISIBLE_DEVICES": "-1", "DS_COVID_DEADLINE": "1"}  # stops after every epoch but the last
    command = [sys.executable, str(SCRIPT), "--seeds", "42"]
    codes = []
    while len(codes) < MAX_RUNS and (not codes or codes[-1] == 75):
        result = subprocess.run(
            command, cwd=workspace, env=os.environ | env, capture_output=True, text=True, timeout=600, check=False
        )
        codes.append(result.returncode)
    logs = {p.parent.name: p.read_text(encoding="utf-8") for p in workspace.glob("data/experiments/pretrained/*/run.log")}
    details = "\n".join([result.stdout, result.stderr[-2000:], *(log[-2000:] for log in logs.values())])
    assert codes == [75, 75, 0], details  # InceptionV3 is stopped once in each of its two phases
    assert "Reprise : phase head" in logs["inception_v3_seed-42"]
    assert "Reprise : phase fine_tune" in logs["inception_v3_seed-42"]

    scores = json.loads((workspace / "outputs/pretrained_comparison.json").read_text(encoding="utf-8"))["per_seed"]["42"]
    assert (scores["cnn"]["epochs"], scores["inception_v3"]["epochs"]) == (2, 4)
    image_sets = {"val": "data/experiments/pretrained/val-42", "test": "data/processed"}
    for name, folder in image_sets.items():
        report = workspace / f"outputs/pretrained_comparison/inception_v3_seed-42/{name}/evaluation_report.json"
        matrix = json.loads(report.read_text(encoding="utf-8"))["confusion_matrix"]
        assert np.sum(matrix) == len(np.load(workspace / folder / "y_test.npy"))
