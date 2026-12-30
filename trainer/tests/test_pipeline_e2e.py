"""Full pipeline on CPU: `dvc repro` over fake images, interrupted then resumed.

Two workspaces run at the same time. One runs every stage, with U-Nets reduced to one epoch
because it trains three of them. The other trains the final U-Net alone, long enough to be
interrupted in both of its phases.
"""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGES_PER_CLASS = 20
MAX_RUNS = 5
PIPELINE, SEGMENTATION = "pipeline", "segmentation"
TARGETS = {PIPELINE: [], SEGMENTATION: ["evaluate_segmentation"]}  # no target: every stage
SHORT_UNET = {"freeze_epochs": 1, "fine_tune_epochs": 0}


def _write_fake_dataset(root: Path, classes: list[str]) -> None:
    """Noise images whose brightness depends on the class, with two square lungs."""
    rng = np.random.default_rng(0)
    mask = np.zeros((64, 64), "uint8")
    mask[12:52, 8:28] = mask[12:52, 36:56] = 255
    for label, name in enumerate(classes):
        for sub in ("images", "masks"):
            (root / name / sub).mkdir(parents=True)
        for i in range(IMAGES_PER_CLASS):
            image = rng.integers(10 + 50 * label, 60 + 50 * label, (74, 74), "uint8")
            cv2.imwrite(str(root / name / "images" / f"{name}-{i}.png"), image)
            cv2.imwrite(str(root / name / "masks" / f"{name}-{i}.png"), mask)


def _repro(workspace: Path, *targets: str, **extra_env: str) -> subprocess.CompletedProcess:
    return _run(workspace, "-m", "dvc", "repro", *targets, **extra_env)


def _small_params() -> dict:
    """Keep the real pipeline options, only smaller."""
    params = yaml.safe_load((REPO_ROOT / "params.yaml").read_text(encoding="utf-8"))
    params["preprocess"] |= {"img_size": [64, 64]}
    params["train"] |= {"epochs": 2, "batch_size": 16, "views_per_epoch": 2}
    params["segmentation"] |= {
        "encoder_weights": None, "freeze_epochs": 2, "fine_tune_epochs": 2, "min_val_dice": 0.0,
    }
    return params


def _run(workspace: Path, *args: str, **extra_env: str) -> subprocess.CompletedProcess:
    """Run Python in a workspace, cut off from the caller's credentials and settings."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DAGSHUB_", "DS_COVID_", "PYTHONPATH"))}
    env |= {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}",
        "MLFLOW_TRACKING_URI": f"sqlite:///{workspace}/mlflow.db",
        "CUDA_VISIBLE_DEVICES": "-1", "DVC_NO_ANALYTICS": "1", **extra_env,
    }
    return subprocess.run(
        [sys.executable, *args],
        cwd=workspace, env=env, capture_output=True, text=True, timeout=600, check=False,
    )


def _make_workspace(workspace: Path, dataset: Path, params: dict) -> None:
    """Copy the pipeline with small params; data/raw is a link, like /kaggle/input."""
    shutil.copytree(REPO_ROOT / "trainer/scripts", workspace / "trainer/scripts")
    shutil.copytree(REPO_ROOT / "trainer/src", workspace / "trainer/src")
    shutil.copy(REPO_ROOT / "dvc.yaml", workspace)
    (workspace / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    (workspace / "data").mkdir()
    (workspace / "data/raw").symlink_to(dataset)
    subprocess.run(
        [sys.executable, "-m", "dvc", "init", "--no-scm", "-q"], cwd=workspace, check=True
    )


def _run_until_done(workspace: Path, targets: list[str]) -> list[subprocess.CompletedProcess]:
    """Use an expired deadline: training stops after every epoch that is not the last."""
    runs = []
    while len(runs) < MAX_RUNS and (not runs or runs[-1].returncode != 0):
        runs.append(_repro(workspace, *targets, DS_COVID_DEADLINE="1"))
    return runs


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run both workspaces concurrently. Returns {name: (workspace, runs)}."""
    dataset = tmp_path_factory.mktemp("input")
    classes = list(_small_params()["preprocess"]["classes"])
    _write_fake_dataset(dataset / "COVID-19_Radiography_Dataset", classes)
    workspaces = {name: tmp_path_factory.mktemp(name) for name in TARGETS}
    full, segmentation = _small_params(), _small_params()
    full["segmentation"] |= SHORT_UNET
    _make_workspace(workspaces[PIPELINE], dataset, full)
    _make_workspace(workspaces[SEGMENTATION], dataset, segmentation)
    with ThreadPoolExecutor() as pool:
        runs = pool.map(_run_until_done, workspaces.values(), TARGETS.values())
        return {t: (w, r) for (t, w), r in zip(workspaces.items(), runs, strict=True)}


def _read_json(workspace: Path, name: str) -> dict:
    return json.loads((workspace / "outputs" / name).read_text(encoding="utf-8"))


def test_every_declared_stage_has_run(pipeline):
    declared = set(yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"])
    lock = yaml.safe_load((pipeline[PIPELINE][0] / "dvc.lock").read_text(encoding="utf-8"))
    assert {name.split("@")[0] for name in lock["stages"]} == declared


# one interruption per phase with an epoch left: classifier | U-Net freeze, U-Net fine-tuning
@pytest.mark.parametrize(("name", "interruptions"), [(PIPELINE, 1), (SEGMENTATION, 2)])
def test_completes_after_the_expected_interruptions(pipeline, name, interruptions):
    _, runs = pipeline[name]
    logs = [r.stdout + r.stderr for r in runs]
    assert runs[-1].returncode == 0, logs[-1][-3000:]
    assert len(runs) == interruptions + 1, "\n".join(log[-1500:] for log in logs)
    assert all("arrêt après l'epoch 1" in log for log in logs[:-1])
    assert all("[INFO] Reprise" in log for log in logs[1:])


@pytest.mark.parametrize("name", TARGETS)
def test_nothing_is_left_to_run(pipeline, name):
    workspace, _ = pipeline[name]
    result = _repro(workspace, *TARGETS[name])
    assert result.returncode == 0
    assert "Data and pipelines are up to date" in result.stdout + result.stderr
    assert not any((workspace / "data/checkpoints").iterdir())


@pytest.mark.parametrize("folder", ["processed", "processed/segmentation"])
def test_datasets_are_complete_and_uint8(pipeline, folder):
    data = pipeline[PIPELINE][0] / "data" / folder
    x_train = np.load(data / "X_train.npy", mmap_mode="r")
    assert x_train.dtype == np.uint8
    assert x_train.shape == (4 * 16, 64, 64, 1)  # 80% train, originals only
    assert len(np.load(data / "X_test.npy", mmap_mode="r")) == 4 * 4
    assert len(np.load(data / "ids_train.npy")) == len(x_train)


def test_classification_reports(pipeline):
    workspace, _ = pipeline[PIPELINE]
    assert (workspace / "data/models/classification.keras").exists()
    assert _read_json(workspace, "metrics.json")["epochs"] == 2
    assert np.sum(_read_json(workspace, "evaluation_report.json")["confusion_matrix"]) == 16


def test_segmentation_reports(pipeline):
    workspace, _ = pipeline[SEGMENTATION]
    assert (workspace / "data/models/segmentation.keras").exists()
    metrics = _read_json(workspace, "segmentation_metrics.json")
    assert (metrics["freeze_epochs_run"], metrics["fine_tune_epochs_run"]) == (2, 2)
    assert _read_json(workspace, "segmentation_evaluation_report.json")["n_test"] == 16


def test_auxiliary_unets_are_never_registered(pipeline):
    workspace, _ = pipeline[PIPELINE]
    for half in (1, 2):
        assert (workspace / f"data/models/mask_unet_{half}.keras").stat().st_size > 0
        assert not _read_json(workspace, f"mask_unet_{half}_metrics.json")["registered"]
    assert _read_json(workspace, "segmentation_metrics.json")["registered"]


def test_the_evaluation_uses_the_unet_test_masks(pipeline):
    workspace, _ = pipeline[PIPELINE]
    report = _read_json(workspace, "mask_comparison.json")
    accuracy = _read_json(workspace, "evaluation_report.json")["accuracy"]
    assert report["n_test"] == 16
    assert report["unet_masks"]["accuracy"] == pytest.approx(accuracy)


def test_training_masks_are_compared(pipeline):
    """The whole experiment, with one seed and real (tiny) trainings."""
    workspace, _ = pipeline[PIPELINE]
    pipeline_model = (workspace / "data/models/classification.keras").read_bytes()
    params = _small_params()  # resuming is already covered: one epoch is enough
    params["train"] |= {"epochs": 1, "views_per_epoch": 1}
    params_file = workspace / "experiment_params.yaml"
    params_file.write_text(yaml.safe_dump(params), encoding="utf-8")
    result = _run(
        workspace, "trainer/scripts/compare_train_masks.py", "--seeds", "42",
        DS_COVID_PARAMS_FILE=str(params_file),
    )
    logs = [p.read_text(encoding="utf-8")[-1500:] for p in workspace.glob("data/experiments/train_masks/*/run.log")]
    assert result.returncode == 0, "\n".join([result.stdout, result.stderr[-3000:], *logs])

    scores = _read_json(workspace, "train_masks_comparison.json")["per_seed"]["42"]
    assert scores["dataset"].keys() == scores["unet"].keys() == {"val", "test", "epochs"}
    for run in ("masks-dataset_seed-42", "masks-unet_seed-42"):
        folder = workspace / "outputs/train_masks_comparison" / run
        assert (folder / "classification.keras").exists()
        report = json.loads((folder / "test/evaluation_report.json").read_text(encoding="utf-8"))
        assert np.sum(report["confusion_matrix"]) == 16
    assert (workspace / "data/models/classification.keras").read_bytes() == pipeline_model


def test_dataset_training_masks_skip_the_auxiliary_unets(pipeline):
    """Last: changes the parameters of the workspace."""
    workspace, _ = pipeline[PIPELINE]
    before = np.load(workspace / "data/processed/X_train.npy")
    test_before = np.load(workspace / "data/processed/X_test.npy")
    params = yaml.safe_load((workspace / "params.yaml").read_text(encoding="utf-8"))
    params["preprocess"]["train_masks"] = "dataset"
    (workspace / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    result = _repro(workspace, "preprocess")
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    assert _read_json(workspace, "mask_unet_1_metrics.json") == {"skipped": True}
    assert not np.array_equal(np.load(workspace / "data/processed/X_train.npy"), before)
    np.testing.assert_array_equal(np.load(workspace / "data/processed/X_test.npy"), test_before)
