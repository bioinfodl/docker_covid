"""Running the pipeline scripts apart: nothing shared, no failure hidden."""
import subprocess

import pytest
from ds_covid import experiments


@pytest.mark.parametrize(("codes", "expected"), [([0, 0], 0), ([0, 75], 75), ([0, -9], -9)])
def test_a_failed_or_killed_job_is_reported(monkeypatch, codes, expected):
    monkeypatch.setattr(experiments, "list_gpus", lambda: ["0", "1"])
    assert experiments.run_on_free_gpus([lambda gpu, c=c: c for c in codes]) == expected


def test_a_failed_script_stops_the_next_ones(monkeypatch, tmp_path):
    started = []

    def fake_run(command, **_):
        started.append(command[1])
        return subprocess.CompletedProcess(command, 75)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert experiments.run_scripts("x", [("train.py", {}), ("evaluate.py", {})], tmp_path / "log") == 75
    assert len(started) == 1


def test_experiments_never_reach_the_shared_mlflow(monkeypatch, tmp_path):
    monkeypatch.setenv("DAGSHUB_TOKEN", "x")
    env = experiments.isolated_env(tmp_path / "p.yaml", tmp_path, tmp_path, tmp_path)
    assert not any(value for name, value in env.items() if name.startswith("DAGSHUB_"))
    assert env["MLFLOW_TRACKING_URI"].startswith("sqlite:///")
