"""Paths default to the repository and follow the environment when it is set."""
import importlib

import pytest
from ds_covid import paths


@pytest.fixture(autouse=True)
def restore_module(monkeypatch):
    for name in ("DATA", "RAW", "OUTPUTS", "CHECKPOINTS"):
        monkeypatch.delenv(f"DS_COVID_{name}_DIR", raising=False)
    yield
    monkeypatch.undo()
    importlib.reload(paths)


def test_defaults_match_dvc_layout():
    importlib.reload(paths)
    assert paths.RAW_DIR == paths.REPO_ROOT / "data/raw/COVID-19_Radiography_Dataset"
    assert paths.SEGMENTATION_DIR == paths.REPO_ROOT / "data/processed/segmentation"
    assert (paths.REPO_ROOT / "dvc.yaml").exists()


def test_raw_can_be_read_only_while_outputs_go_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setenv("DS_COVID_RAW_DIR", "/kaggle/input/x")
    monkeypatch.setenv("DS_COVID_DATA_DIR", str(tmp_path))
    importlib.reload(paths)
    assert str(paths.RAW_DIR) == "/kaggle/input/x"
    assert paths.MODELS_DIR == tmp_path / "models"
