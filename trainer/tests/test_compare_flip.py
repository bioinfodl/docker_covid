"""Comparison of trainings with and without the horizontal flip (trainings are faked)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import compare_flip  # noqa: E402

PARAMS = {
    "augment": {"flip_horizontal": True, "random_seed": 42, "rotation_range": 15},
    "preprocess": {"random_seed": 42, "test_split": 0.2},
    "train": {"epochs": 30},
}


@pytest.fixture
def trainings(monkeypatch, tmp_path):
    """Replace train.py and evaluate.py. Returns the environments they received."""
    calls = []

    def fake_run(command, env=None, **_):
        if command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(command, 0, stdout="GPU 0: T4\nGPU 1: T4\n")
        calls.append(env)
        params = yaml.safe_load(open(env["DS_COVID_PARAMS_FILE"], encoding="utf-8"))
        accuracy = 0.9 if params["augment"]["flip_horizontal"] else 0.8
        name, content = ("metrics.json", {"val_accuracy": accuracy, "epochs": 3})
        if command[1].endswith("evaluate.py"):
            name = "evaluation_report.json"
            content = {"accuracy": accuracy, "report": {"macro avg": {"f1-score": 1}, "COVID": {"recall": 1}}}
        with open(f"{env['DS_COVID_OUTPUTS_DIR']}/{name}", "w", encoding="utf-8") as f:
            json.dump(content, f)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("DAGSHUB_TOKEN", "x")
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(PARAMS), encoding="utf-8")
    for name, path in {
        "PARAMS_FILE": "params.yaml", "DATA_DIR": "data", "PROCESSED_DIR": "processed",
        "CHECKPOINTS_DIR": "ckpt", "RUNS_DIR": "out/runs", "REPORT_FILE": "out/report.json",
    }.items():
        monkeypatch.setattr(compare_flip, name, tmp_path / path)
    return calls


def test_only_the_flip_and_the_seeds_change():
    changed = compare_flip.build_params(PARAMS, flip=False, seed=43)
    assert changed["augment"] == {"flip_horizontal": False, "random_seed": 43, "rotation_range": 15}
    assert changed["preprocess"] == {"random_seed": 43, "test_split": 0.2}
    assert changed["train"] == PARAMS["train"]


def test_reports_the_gain_and_does_not_repeat_finished_runs(trainings, tmp_path):
    compare_flip.main()
    report = json.loads((tmp_path / "out/report.json").read_text(encoding="utf-8"))
    assert report["mean_gain"] == pytest.approx(0.1)
    assert report["keep_flip"]
    assert len(trainings) == 2 * 2 * len(compare_flip.SEEDS)
    assert {env["CUDA_VISIBLE_DEVICES"] for env in trainings} <= {"0", "1"}
    assert not any(env["DAGSHUB_TOKEN"] for env in trainings)

    compare_flip.main()
    assert len(trainings) == 2 * 2 * len(compare_flip.SEEDS)


def test_flip_is_dropped_unless_better_for_every_seed():
    def pair(on, off):
        return {"flip_on": {"val_accuracy": on}, "flip_off": {"val_accuracy": off}}

    assert not compare_flip.summarize({1: pair(0.95, 0.90), 2: pair(0.90, 0.91)})["keep_flip"]
