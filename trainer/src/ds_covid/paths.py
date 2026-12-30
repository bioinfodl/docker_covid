"""Data locations, overridable by environment variables.

Defaults are the repository folders declared in dvc.yaml. DVC only tracks those: when
running through `dvc repro`, link data/raw to a read-only dataset instead of overriding
(see trainer/kaggle/run.sh). Checkpoints are not a DVC output and can live anywhere.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _from_env(name: str, default: Path) -> Path:
    """Return the path set in the environment, or the default when unset or empty."""
    return Path(os.environ.get(name) or default)


PARAMS_FILE = _from_env("DS_COVID_PARAMS_FILE", REPO_ROOT / "params.yaml")
DATA_DIR = _from_env("DS_COVID_DATA_DIR", REPO_ROOT / "data")
RAW_DIR = _from_env("DS_COVID_RAW_DIR", DATA_DIR / "raw" / "COVID-19_Radiography_Dataset")
AUGMENTED_DIR = DATA_DIR / "augmented"
PROCESSED_DIR = DATA_DIR / "processed"
SEGMENTATION_DIR = PROCESSED_DIR / "segmentation"
PREDICTED_MASKS_DIR = DATA_DIR / "predicted_masks"
MODELS_DIR = DATA_DIR / "models"
OUTPUTS_DIR = _from_env("DS_COVID_OUTPUTS_DIR", REPO_ROOT / "outputs")
CHECKPOINTS_DIR = _from_env("DS_COVID_CHECKPOINTS_DIR", DATA_DIR / "checkpoints")
