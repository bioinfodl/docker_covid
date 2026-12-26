"""Full pipeline on CPU: `dvc repro` over fake images, interrupted then resumed.

The classification and U-Net branches only share the augment stage: each runs in its own
workspace, both at the same time. compare_masks, which needs both models, is then run
on its own. Together they cover every stage of dvc.yaml.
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
CLASSIFICATION, SEGMENTATION = "evaluate", "evaluate_segmentation"
NEEDS_BOTH = "compare_masks"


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


def _repro(workspace: Path, target: str, **extra_env: str) -> subprocess.CompletedProcess:
    return _run(workspace, "-m", "dvc", "repro", target, **extra_env)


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


def _make_workspace(workspace: Path, dataset: Path) -> None:
    """Copy the pipeline with small params; data/raw is a link, like /kaggle/input."""
    shutil.copytree(REPO_ROOT / "trainer/scripts", workspace / "trainer/scripts")
    shutil.copytree(REPO_ROOT / "trainer/src", workspace / "trainer/src")
    shutil.copy(REPO_ROOT / "dvc.yaml", workspace)
    (workspace / "params.yaml").write_text(yaml.safe_dump(_small_params()), encoding="utf-8")
    (workspace / "data").mkdir()
    (workspace / "data/raw").symlink_to(dataset)
    subprocess.run(
        [sys.executable, "-m", "dvc", "init", "--no-scm", "-q"], cwd=workspace, check=True
    )


def _run_until_done(workspace: Path, target: str) -> list[subprocess.CompletedProcess]:
    """Use an expired deadline: training stops after every epoch that is not the last."""
    runs = []
    while len(runs) < MAX_RUNS and (not runs or runs[-1].returncode != 0):
        runs.append(_repro(workspace, target, DS_COVID_DEADLINE="1"))
    return runs


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run both branches concurrently. Returns {target: (workspace, runs)}."""
    dataset = tmp_path_factory.mktemp("input")
    classes = list(_small_params()["preprocess"]["classes"])
    _write_fake_dataset(dataset / "COVID-19_Radiography_Dataset", classes)
    workspaces = {t: tmp_path_factory.mktemp(t) for t in (CLASSIFICATION, SEGMENTATION)}
    for workspace in workspaces.values():
        _make_workspace(workspace, dataset)
    with ThreadPoolExecutor() as pool:
        runs = pool.map(_run_until_done, workspaces.values(), workspaces)
        return {t: (w, r) for (t, w), r in zip(workspaces.items(), runs, strict=True)}


def _read_json(workspace: Path, name: str) -> dict:
    return json.loads((workspace / "outputs" / name).read_text(encoding="utf-8"))


def test_the_targets_cover_the_whole_pipeline(pipeline):
    declared = set(yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"])
    locks = [yaml.safe_load((w / "dvc.lock").read_text(encoding="utf-8")) for w, _ in pipeline.values()]
    assert set().union(*(lock["stages"] for lock in locks)) == declared - {NEEDS_BOTH}


# one interruption per phase with an epoch left: classifier | U-Net freeze, U-Net fine-tuning
@pytest.mark.parametrize(("target", "interruptions"), [(CLASSIFICATION, 1), (SEGMENTATION, 2)])
def test_completes_after_the_expected_interruptions(pipeline, target, interruptions):
    _, runs = pipeline[target]
    logs = [r.stdout + r.stderr for r in runs]
    assert runs[-1].returncode == 0, logs[-1][-3000:]
    assert len(runs) == interruptions + 1, "\n".join(log[-1500:] for log in logs)
    assert all("arrêt après l'epoch 1" in log for log in logs[:-1])
    assert all("[INFO] Reprise" in log for log in logs[1:])


@pytest.mark.parametrize("target", [CLASSIFICATION, SEGMENTATION])
def test_nothing_is_left_to_run(pipeline, target):
    workspace, _ = pipeline[target]
    result = _repro(workspace, target)
    assert result.returncode == 0
    assert "Data and pipelines are up to date" in result.stdout + result.stderr
    assert not any((workspace / "data/checkpoints").iterdir())


@pytest.mark.parametrize(
    ("target", "folder"), [(CLASSIFICATION, "processed"), (SEGMENTATION, "processed/segmentation")]
)
def test_datasets_are_complete_and_uint8(pipeline, target, folder):
    data = pipeline[target][0] / "data" / folder
    x_train = np.load(data / "X_train.npy", mmap_mode="r")
    assert x_train.dtype == np.uint8
    assert x_train.shape == (4 * 16, 64, 64, 1)  # 80% train, originals only
    assert len(np.load(data / "X_test.npy", mmap_mode="r")) == 4 * 4
    assert len(np.load(data / "ids_train.npy")) == len(x_train)


def test_classification_reports(pipeline):
    workspace, _ = pipeline[CLASSIFICATION]
    assert (workspace / "data/models/classification.keras").exists()
    assert _read_json(workspace, "metrics.json")["epochs"] == 2
    assert np.sum(_read_json(workspace, "evaluation_report.json")["confusion_matrix"]) == 16


def test_segmentation_reports(pipeline):
    workspace, _ = pipeline[SEGMENTATION]
    assert (workspace / "data/models/segmentation.keras").exists()
    metrics = _read_json(workspace, "segmentation_metrics.json")
    assert (metrics["freeze_epochs_run"], metrics["fine_tune_epochs_run"]) == (2, 2)
    assert _read_json(workspace, "segmentation_evaluation_report.json")["n_test"] == 16


def test_masks_are_compared_on_the_whole_test_set(pipeline):
    workspace, _ = pipeline[CLASSIFICATION]
    shutil.copy(pipeline[SEGMENTATION][0] / "data/models/segmentation.keras", workspace / "data/models")
    result = _run(workspace, "trainer/scripts/compare_masks.py")
    assert result.returncode == 0, result.stderr[-3000:]
    report = _read_json(workspace, "mask_comparison.json")
    accuracy = _read_json(workspace, "evaluation_report.json")["accuracy"]
    assert report["n_test"] == 16
    assert report["dataset_masks"]["accuracy"] == pytest.approx(accuracy)


def test_training_masks_are_compared(pipeline):
    """The whole experiment, with one seed and real (tiny) trainings."""
    workspace, segmentation = pipeline[CLASSIFICATION][0], pipeline[SEGMENTATION][0]
    shutil.copy(segmentation / "data/models/segmentation.keras", workspace / "data/models")
    shutil.copytree(
        segmentation / "data/processed/segmentation", workspace / "data/processed/segmentation",
        dirs_exist_ok=True,
    )
    pipeline_model = (workspace / "data/models/classification.keras").read_bytes()
    params = _small_params()  # resuming is already covered: one epoch each is enough
    params["train"] |= {"epochs": 1, "views_per_epoch": 1}
    params["segmentation"] |= {"freeze_epochs": 1, "fine_tune_epochs": 0}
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
    tested = [
        np.sum(_read_json(workspace, f"train_masks_comparison/{run}/test/evaluation_report.json")["confusion_matrix"])
        for run in ("masks-dataset_seed-42", "masks-unet_seed-42")
    ]
    assert tested == [16, 16]
    assert (workspace / "data/models/classification.keras").read_bytes() == pipeline_model
